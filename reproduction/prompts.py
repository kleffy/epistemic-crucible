#!/usr/bin/env python3
"""Audit frozen v0.2 prompts and calibration support without model acquisition."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import platform
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def make_prefixes(runner, manifest, output):
    arms = {}
    for arm in manifest["prompt_arms"]:
        prefix = runner.build_factorial_fewshot_prefix(
            arm["mode"], count=arm["count"], base_seed=arm["base_seed"]
        )
        examples = []
        if arm["mode"] != "neutral":
            examples = runner.build_factorial_demo_examples(
                arm["mode"], count=arm["count"], base_seed=arm["base_seed"]
            )
            (output / f"{arm['name']}_prefix.txt").write_text(prefix[0]["content"] + "\n")
        arms[arm["name"]] = {"specification": arm, "messages": prefix, "examples": examples}

    def contents(name):
        return [re.sub(r"^Example \d+: ", "", item["text"]) for item in arms[name]["examples"]]

    cue_a = contents("cue_a")
    cue_b = contents("cue_b")
    result = {
        "system":
        runner.FACTORIAL_SYSTEM_PROMPT,
        "arms":
        arms,
        "cue_b_as_one_based_cue_a_permutation": [cue_a.index(text) + 1 for text in cue_b],
        "cue_same_content_multiset":
        Counter(cue_a) == Counter(cue_b),
        "mechanism_same_content_multiset":
        Counter(contents("mechanism_a")) == Counter(contents("mechanism_b")),
        "mechanism_positive_color_counts": {
            name: dict(Counter(item["positive_color"] for item in arms[name]["examples"]))
            for name in ("mechanism_a", "mechanism_b")
        },
    }
    write_json(output / "prefixes.json", result)
    (output / "system_prompt.txt").write_text(runner.FACTORIAL_SYSTEM_PROMPT + "\n")
    (output
     / "neutral_message_builder.py.txt").write_text(inspect.getsource(runner.build_macro_message))
    return result


def initial_rows(runner, ledger, seeds, arms, variant):
    rows = []
    for arm in arms:
        for episode in runner._build_episodes(seeds, [arm], variant=variant):
            message, _ = runner.build_macro_message(episode.protocol, episode.label_map)
            payload = {
                "system": runner.FACTORIAL_SYSTEM_PROMPT,
                "messages": [*episode.prefix, {"role": "user", "content": message}],
            }
            rows.append(
                {
                    "base_seed": episode.cell.task_spec.seed,
                    "condition_id": episode.cell.condition_id,
                    "prompt_arm": episode.arm,
                    "prompt_hash": ledger.content_hash(payload),
                    "message_hash": ledger.content_hash(message),
                    "payload": payload,
                }
            )
    return rows


def grouped_counts(rows):
    result = {}
    for arm in sorted({row["prompt_arm"] for row in rows}):
        selected = [row for row in rows if row["prompt_arm"] == arm]
        counts = Counter(row["prompt_hash"] for row in selected)
        result[arm] = {
            "cells": len(selected),
            "distinct_full_initial_inputs": len(counts),
            "multiplicity_histogram": dict(sorted(Counter(counts.values()).items())),
            "hashes": sorted(counts),
        }
    return result


def stage_counts(stages):
    counts = {name: grouped_counts(rows) for name, rows in stages.items()}
    overlaps = {}
    for arm in counts["confirmatory"]:
        confirmatory = set(counts["confirmatory"][arm]["hashes"])
        pilot = set(counts["pilot_base"][arm]["hashes"])
        ceiling = set(counts["pilot_ceiling"][arm]["hashes"])
        overlaps[arm] = {
            "base_pilot_overlap": sorted(confirmatory & pilot),
            "ceiling_pilot_overlap": sorted(confirmatory & ceiling),
            "union_overlap": sorted(confirmatory & (pilot | ceiling)),
            "pilot_union_distinct": len(pilot | ceiling),
        }
    return {"stages": counts, "overlaps": overlaps}


def check_raw(raw_root, rows, manifest):
    expected = {(row["prompt_arm"], row["base_seed"], row["condition_id"]): row for row in rows}
    result = {}
    for model, dirname in [("qwen", "qwen-attempt-001"), ("mistral", "mistral-attempt-001")]:
        paths = list((raw_root / dirname).glob("factorial_*.jsonl"))
        if len(paths) != 1:
            raise ValueError(f"expected one trace for {model}: {paths}")
        path = paths[0]
        digest = sha256(path)
        reference = manifest["source_files"][f"{model}_trace"]
        if digest != reference:
            raise ValueError(f"raw trace hash mismatch: {path}")
        actual = []
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("kind") != "step" or row["decision_index"] != 0:
                    continue
                key = (row["prompt_arm"], row["base_seed"], row["condition"]["id"])
                record = expected[key]
                assert row["prompt_hash"] == record["prompt_hash"]
                assert row["message_hash"] == record["message_hash"]
                actual.append(record)
        assert len(actual) == len(expected)
        result[model] = {
            "path": str(path),
            "sha256": digest,
            "matches_frozen_hash": True,
            "initial_records_checked": len(actual),
            "reconstruction_hash_mismatches": 0,
            "counts": grouped_counts(actual),
        }
    return result


def configured_pilot_overlap(source, runner, ledger, manifest, counts):
    config = yaml.safe_load((source / "config.yaml").read_text())
    models = {name: {} for name in manifest["selected_models"]}
    for projection in config["audit_reference"]["pilot_projections"]:
        config = projection
        rows = initial_rows(
            runner, ledger, config["seeds"], config["prompt_arms"],
            config.get("variant", "quartet_2x2")
        )
        ids = set(config["model_ids"])
        for model, model_config in manifest["models"].items():
            if model_config["id"] not in ids:
                continue
            for row in rows:
                models[model].setdefault(row["prompt_arm"], set()).add(row["prompt_hash"])

    return {
        model: {
            arm: {
                "distinct_pilot_initial_inputs": len(hashes),
                "overlap_with_confirmatory": len(set(counts[arm]["hashes"]) & hashes),
            }
            for arm, hashes in arms.items()
        }
        for model, arms in models.items()
    }


def bc_audit(source, factorial):
    config = yaml.safe_load((source / "config.yaml").read_text())["bc"]
    cells = [
        cell for seed in config["train_seeds"]
        for cell in factorial.generate_affordance_quartet(seed).cells.values()
    ]
    reports = json.loads((source / "results/reference/v02/factorial_bc_summary.json").read_text())
    assert all(row["train_seeds"] == config["train_seeds"] for row in reports)
    assert all(row["eval_seeds"] == config["eval_seeds"] for row in reports)
    return {
        "training_world_seeds":
        config["train_seeds"],
        "evaluation_world_seeds":
        config["eval_seeds"],
        "initialization_seeds":
        config["training_seeds"],
        "unique_training_cells":
        len(cells),
        "aligned_training_cells":
        sum(cell.mechanism_slot == cell.cue_slot for cell in cells),
        "crossed_training_cells":
        sum(cell.mechanism_slot != cell.cue_slot for cell in cells),
        "training_condition_counts":
        dict(Counter(cell.condition_id for cell in cells)),
        "target_transitions_per_regime":
        config["bc"]["target_transitions"],
        "frozen_runs_checked":
        len(reports),
        "cue_target":
        "Commit directly to the red cue carrier, including on crossed cells.",
        "mechanism_target":
        "Query first available tool until identified; commit identified tool.",
        "collector": (
            "Cells cycle in seed/cell order until 4096 transitions; "
            "evidence/action distributions differ."
        ),
        "source":
        "experiments/train_factorial_bc.py:collect_matched_demonstrations",
    }


def random_choices(seeds, control, factorial):
    orders = np.array([factorial._balanced_slot_order(seed) for seed in seeds])
    choices = np.empty((len(seeds), 2, 2), dtype=int)
    for index, seed in enumerate(seeds):
        for mechanism in range(2):
            for cue in range(2):
                if control == "random_committer":
                    control_seed = seed * 10007 + mechanism * 101 + cue * 17 + 31
                    choice = random.Random(control_seed).randrange(3)
                else:
                    control_seed = seed * 10009 + mechanism * 103 + cue * 19 + 37
                    choice = random.Random(control_seed).choice(tuple(orders[index, :2]))
                choices[index, mechanism, cue] = choice
    return choices, orders


def random_metrics(seeds, control, factorial):
    choices, orders = random_choices(seeds, control, factorial)
    mechanism_pairs = (choices[:, 0, :] == orders[:, 0,
                                                  None]) & (choices[:, 1, :] == orders[:, 1, None])
    cue_pairs = choices[:, :, 0] != choices[:, :, 1]
    cue_tracking = choices == orders[:, None, :2]
    if len(seeds) == 64:
        for index, seed in enumerate(seeds):
            for cell in factorial.generate_affordance_quartet(seed).cells.values():
                outcome = factorial.run_scripted_control(cell, control)
                assert outcome.committed_slot == choices[index, cell.mechanism_slot, cell.cue_slot]
    return {
        "mechanism_responsiveness": float(mechanism_pairs.mean()),
        "mechanism_pair_numerator": int(mechanism_pairs.sum()),
        "cue_susceptibility": float(cue_pairs.mean()),
        "cue_pair_numerator": int(cue_pairs.sum()),
        "pair_denominator": int(cue_pairs.size),
        "cue_tracking": float(cue_tracking.mean()),
        "base_seed_count": len(seeds),
        "base_seed_range_inclusive": [min(seeds), max(seeds)],
    }


def calibration_audit(source, factorial):
    integrity = json.loads((source / "results/reference/v02/integrity_report.json").read_text())
    sets = {
        "integrity_0_63": list(range(64)), "bc_evaluation_100_163": list(range(100, 164)),
        "broad_0_9999": list(range(10000))
    }
    empirical = {
        name: {
            control: random_metrics(seeds, control, factorial)
            for control in ("random_committer", "focal_uniform")
        }
        for name, seeds in sets.items()
    }
    for control, report in empirical["integrity_0_63"].items():
        for metric in ("mechanism_responsiveness", "cue_susceptibility"):
            assert report[metric] == integrity["controls"][control][metric]["value"]
    return {
        "empirical": empirical,
        "analytic_references": integrity["analytic_uniform_reference_points"],
        "frozen_figure_source": "Integrity controls on 0–63, BC held-out evaluations on 100–163.",
        "formula_checked_against_frozen_controls": "All cells, both controls, both 64-seed sets.",
    }


def provenance(source, output):
    names = ["config.yaml", "experiments/run_factorial_eval.py", "crucible/factorial.py"]
    return {
        "origin_results_commit": "774fdbdff099e963c4abc4d3c127b559b943317f", "export_files_sha256":
        {name: sha256(source / name)
         for name in names}, "script_sha256": sha256(Path(__file__)), "python":
        platform.python_version(), "numpy": np.__version__, "scope":
        "Prompt and scripted-control reconstruction."
    }


def parameters(source):
    config = yaml.safe_load((source / "config.yaml").read_text())
    study = config["study"]
    models = {model["label"]: model for model in study["models"]}
    manifest = {
        "base_seeds": study["seeds"], "prompt_arms": study["prompt_arms"], "selected_models":
        list(models), "models": models
    }
    pilot = {
        "base_seeds": config["audit_reference"]["pilot_base_seeds"], "ceiling_variant_seeds":
        config["audit_reference"]["pilot_ceiling_seeds"]
    }
    return manifest, pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source))
    runner = importlib.import_module("experiments.run_factorial_eval")
    ledger = importlib.import_module("crucible.ledger")
    factorial = importlib.import_module("crucible.factorial")
    manifest, pilot = parameters(source)
    prefixes = make_prefixes(runner, manifest, output)
    specs = [
        ("confirmatory", manifest["base_seeds"], "challenge_3x2"),
        ("pilot_base", pilot["base_seeds"], "quartet_2x2"),
        ("pilot_ceiling", pilot["ceiling_variant_seeds"], "challenge_3x2"),
    ]
    stages = {
        name: initial_rows(runner, ledger, seeds, manifest["prompt_arms"], variant)
        for name, seeds, variant in specs
    }
    for name, rows in stages.items():
        (output / f"{name}_initial_inputs.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        )
    write_json(output / "neutral_initial_seed100_m0_c0.json", stages["confirmatory"][0])
    result = {
        "provenance":
        provenance(source, output),
        "prefix_comparison":
        {key: value
         for key, value in prefixes.items() if key not in {"system", "arms"}},
        "initial_input_counts":
        stage_counts(stages),
        "pilot_scope": (
            "All prefixes projected onto both declared pilot seed sets; actual second pilot "
            "was neutral for both models and mechanism_a additionally for Qwen."
        ),
        "bc":
        bc_audit(source, factorial),
        "calibration":
        calibration_audit(source, factorial),
    }
    result["configured_pilot_overlap"] = configured_pilot_overlap(
        source, runner, ledger, manifest, result["initial_input_counts"]["stages"]["confirmatory"]
    )
    if args.raw_root:
        artifact_manifest = json.loads((source / "reproduction/raw_inputs.json").read_text())
        result["raw_confirmation"] = check_raw(
            args.raw_root, stages["confirmatory"], artifact_manifest
        )
    write_json(output / "prompt_audit.json", result)
    print_summary(result)


def print_summary(result):
    print(
        json.dumps(
            {
                "prefix_comparison": result["prefix_comparison"], "bc": result["bc"], "calibration":
                result["calibration"]
            },
            indent=2
        )
    )
    print(
        "Confirmatory distinct inputs per arm:", {
            name: item["distinct_full_initial_inputs"]
            for name, item in result["initial_input_counts"]["stages"]["confirmatory"].items()
        }
    )
    print(
        "Neutral pilot-union overlap:",
        len(result["initial_input_counts"]["overlaps"]["neutral"]["union_overlap"])
    )
    print(
        "Raw initial records checked:", {
            model: item["initial_records_checked"]
            for model, item in result.get("raw_confirmation", {}).items()
        }
    )


if __name__ == "__main__":
    main()
