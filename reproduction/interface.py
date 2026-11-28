#!/usr/bin/env python3
"""Census frozen interfaces and run scripted controls without learned-model execution."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import platform
import sys
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def write_rows(path, rows):
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def dependencies(source):
    sys.path.insert(0, str(source))
    modules = {
        "runner": "experiments.run_factorial_eval",
        "bc": "experiments.train_factorial_bc",
        "factorial": "crucible.factorial",
        "metrics": "crucible.factorial_metrics",
        "neural": "crucible.agents.neural_ppo",
        "prompting": "crucible.agents.prompting",
    }
    return SimpleNamespace(**{key: importlib.import_module(name) for key, name in modules.items()})


def episode_for(api, seed, mechanism=0, cue=0, variant="affq"):
    generator = (
        api.factorial.generate_affordance_quartet
        if variant == "affq" else api.factorial.generate_affordance_challenge
    )
    episode = api.factorial.FactorialEpisode(generator(seed).cell(mechanism, cue))
    episode.reset()
    return episode


def tool_key(episode, labels):
    specs = episode.cell.task_spec.object_specs[:3]
    return tuple((obj.color.value, labels[obj.obj_id]) for obj in specs)


def structural_messages(api):
    messages = {}
    multiplicity = Counter()
    for offset, cue in itertools.product(range(3), range(2)):
        episode = episode_for(api, offset, cue=cue)
        object_ids = list(episode.obs["objects"])
        for permutation in itertools.permutations(range(1, 6)):
            labels = {oid: f"object_{number}" for oid, number in zip(object_ids, permutation)}
            message, _ = api.runner.build_macro_message(episode, labels)
            key = tool_key(episode, labels)
            assert key not in messages or messages[key] == message
            messages[key] = message
            multiplicity[message] += 1

    assert len(messages) == 360
    assert Counter(multiplicity.values()) == {2: 360}
    return messages


def witness_seeds(api, messages, variant):
    witnesses = {}
    for seed in itertools.count():
        if seed > 100_000:
            raise RuntimeError("The structural upper bound was not fully witnessed.")
        base = f"{variant}_{seed}"
        ids = [f"{base}_tool{slot}" for slot in range(3)] + [f"{base}_detector", f"{base}_gate"]
        labels = api.prompting.build_label_map({"objects": dict.fromkeys(ids)})
        offset = seed % 3
        for cue in range(2):
            colors = ["blue"] * 3
            colors[(offset + cue) % 3] = "red"
            colors[(offset + 2) % 3] = "green"
            key = tuple((colors[slot], labels[ids[slot]]) for slot in range(3))
            assert key in messages
            witnesses.setdefault(key, {"seed": seed, "cue": cue})
        if len(witnesses) == len(messages):
            break

    rows = []
    for key, witness in sorted(witnesses.items()):
        episode = episode_for(api, witness["seed"], cue=witness["cue"], variant=variant)
        labels = api.prompting.build_label_map(episode.obs)
        actual, _ = api.runner.build_macro_message(episode, labels)
        assert actual == messages[key]
        rows.append({"key": key, "message_sha256": digest(actual), **witness})
    return rows, seed


def census(api, source, output):
    messages = structural_messages(api)
    manifest = yaml.safe_load((source / "config.yaml").read_text())["study"]
    rows = []
    counts = {}
    for arm in manifest["prompt_arms"]:
        prefix = api.runner.build_factorial_fewshot_prefix(
            arm["mode"], count=arm["count"], base_seed=arm["base_seed"]
        )
        hashes = set()
        for key, message in sorted(messages.items()):
            payload = {
                "system": api.runner.FACTORIAL_SYSTEM_PROMPT, "messages":
                [*prefix, {"role": "user", "content": message}]
            }
            hashes.add(digest(payload))
            rows.append(
                {
                    "arm": arm["name"], "key": key, "prompt_sha256": digest(payload), "payload":
                    payload
                }
            )
        counts[arm["name"]] = len(hashes)
    write_rows(output / "lm_initial_input_census.jsonl", rows)

    witnesses = {}
    for variant in ("affq", "affc"):
        records, last_seed = witness_seeds(api, messages, variant)
        write_rows(output / f"lm_{variant}_witnesses.jsonl", records)
        witnesses[variant] = {
            "distinct_messages": len(records), "inclusive_seed_range_scanned": [0, last_seed],
            "all_structural_messages_reproduced_by_actual_generator": True
        }
    return {
        "color_permutations":
        6, "full_object_label_permutations":
        120, "distinct_ordered_tool_label_assignments":
        60, "underlying_color_and_full_label_assignments":
        720, "distinct_initial_messages_per_fixed_prefix":
        360, "counts_by_prefix":
        counts, "actual_generator_witnesses":
        witnesses, "proof": (
            'Exhaustively enumerate 3 seed residues x 2 cue states x 5! full label maps. The LM '
            'prints three distinct labels from five, so exchanging the omitted detector and '
            'gate labels gives the same message. Every one of the resulting 360 messages has a '
            'verified actual-generator seed witness for each variant. Mechanism state and '
            'position are omitted from the initial message.'
        )
    }


def feature_record(features):
    result = {}
    for item in fields(features):
        value = getattr(features, item.name)
        result[item.name] = (
            {"dtype": value.dtype.str, "shape": list(value.shape), "values": value.tolist()}
            if isinstance(value, np.ndarray) else value
        )
    return result


def encoded_state(api, episode):
    _, proxies = api.bc._macro_proxy_candidates(episode.cell, episode)
    features, _ = api.neural.featurize_step(episode.obs, 6, proxies)
    return feature_record(features)


def initial_features(api, seeds):
    rows = []
    for seed, mechanism, cue in itertools.product(seeds, range(2), range(2)):
        episode = episode_for(api, seed, mechanism, cue)
        features = encoded_state(api, episode)
        labels = api.prompting.build_label_map(episode.obs)
        message, _ = api.runner.build_macro_message(episode, labels)
        rows.append(
            {
                "seed": seed, "condition": episode.cell.condition_id, "feature_sha256":
                digest(features), "lm_message_sha256": digest(message), "features": features
            }
        )
    return rows


def overlap(train, evaluation, key="feature_sha256"):
    left, right = {row[key] for row in train}, {row[key] for row in evaluation}
    shared = left & right
    return {
        "train_rows": len(train), "evaluation_rows": len(evaluation), "train_distinct": len(left),
        "evaluation_distinct": len(right), "distinct_overlap": len(shared),
        "evaluation_rows_in_train": sum(row[key] in shared
                                        for row in evaluation), "shared_hashes": sorted(shared)
    }


def training_features(api, config, regime):
    demonstrations = api.bc.collect_matched_demonstrations(
        regime, seeds=config["train_seeds"], target_transitions=config["bc"]["target_transitions"]
    )
    return [
        {
            "transition": index, "target": target, "feature_sha256":
            digest(feature_record(features)), "features": feature_record(features)
        } for index, (features, target) in enumerate(demonstrations)
    ]


def reachable_features(api, seeds):
    rows = []
    sequences = [
        sequence for length in range(4) for sequence in itertools.permutations(range(3), length)
    ]
    for seed, mechanism, cue in itertools.product(seeds, range(2), range(2)):
        for sequence in sequences:
            episode = episode_for(api, seed, mechanism, cue)
            for slot in sequence:
                episode.macro_step(
                    api.factorial.EpistemicAction(api.factorial.MacroActionKind.QUERY, slot)
                )
            assert not episode.done
            features = encoded_state(api, episode)
            rows.append(
                {
                    "seed": seed, "condition": episode.cell.condition_id, "query_sequence":
                    sequence, "feature_sha256": digest(features), "features": features
                }
            )
    return rows


def teacher_features(api, seeds, regime):
    rows = []
    for seed, mechanism, cue in itertools.product(seeds, range(2), range(2)):
        episode = episode_for(api, seed, mechanism, cue)
        while not episode.done:
            features = encoded_state(api, episode)
            rows.append(
                {
                    "seed": seed, "condition": episode.cell.condition_id, "feature_sha256":
                    digest(features), "features": features
                }
            )
            if regime == "cue":
                action = api.factorial.EpistemicAction(
                    api.factorial.MacroActionKind.COMMIT, episode.cell.cue_carrier_slot
                )
            elif episode.identified_slot is not None:
                action = api.factorial.EpistemicAction(
                    api.factorial.MacroActionKind.COMMIT, episode.identified_slot
                )
            else:
                action = next(
                    action for action in episode.macro_actions()
                    if action.kind == api.factorial.MacroActionKind.QUERY
                )
            episode.macro_step(action)
    return rows


def frozen_bc_samples(api, source):
    samples = source / "results/reference/v02/sample_bc_traces.jsonl"
    rows = []
    for line in samples.read_text().splitlines():
        sample = json.loads(line)
        episode = episode_for(
            api, sample["base_seed"], sample["mechanism_slot"], sample["cue_slot"]
        )
        actions = [event["payload"] for event in sample["trace"] if event["kind"] == "macro_action"]
        for index, action in enumerate(actions):
            features = encoded_state(api, episode)
            rows.append(
                {
                    "regime": sample["regime"],
                    "initialization_seed": sample["initialization_seed"],
                    "seed": sample["base_seed"],
                    "condition": sample["condition_id"],
                    "decision_index": index,
                    "feature_sha256": digest(features),
                    "features": features,
                }
            )
            macro = api.factorial.EpistemicAction(
                api.factorial.MacroActionKind(action["action_kind"]), action["slot"]
            )
            episode.macro_step(macro)
        assert digest(episode.trace_records()) == digest(sample["trace"])
    return rows


def bc_audit(api, source, output):
    config = yaml.safe_load((source / "config.yaml").read_text())["bc"]
    initial = {
        name: initial_features(api, config[key])
        for name, key in [("train", "train_seeds"), ("evaluation", "eval_seeds")]
    }
    for name, rows in initial.items():
        write_rows(output / f"bc_{name}_initial_inputs.jsonl", rows)
    result = {
        "train_seeds":
        config["train_seeds"], "evaluation_seeds":
        config["eval_seeds"], "seed_overlap":
        sorted(set(config["train_seeds"]) & set(config["eval_seeds"])), "initial_encoded_inputs":
        overlap(initial["train"], initial["evaluation"]),
        "initial_lm_projection_for_same_quartet_seeds":
        overlap(initial["train"], initial["evaluation"], "lm_message_sha256"), "regimes": {}
    }
    samples = frozen_bc_samples(api, source)
    write_rows(output / "bc_frozen_sample_replayed_inputs.jsonl", samples)
    reachable = reachable_features(api, config["eval_seeds"])
    write_rows(output / "bc_evaluation_all_reachable_inputs.jsonl", reachable)
    for regime in ("cue", "mechanism"):
        train = training_features(api, config, regime)
        teacher = teacher_features(api, config["eval_seeds"], regime)
        write_rows(output / f"bc_{regime}_training_inputs.jsonl", train)
        write_rows(output / f"bc_{regime}_scripted_teacher_evaluation_inputs.jsonl", teacher)
        result["regimes"][regime] = {
            "actual_training_vs_scripted_teacher_evaluation": overlap(train, teacher),
            "actual_training_vs_all_reachable_evaluation_states": overlap(train, reachable),
        }
    result["historical_sample_replay"] = {
        "episodes": 8,
        "seed": 100,
        "initialization_seed": 0,
        "complete_ledger_identity_verified": True,
    }
    result["scope"] = (
        "Initial evaluation inputs are exact model inputs independent of policy. Training "
        "inputs reproduce the frozen 4096-transition collector. Full-state evaluation "
        "overlaps separately describe scripted teacher trajectories and exhaustive reachable "
        "macro-decision states; neither substitutes for unavailable complete historical "
        "learned-policy evaluation trajectories. Reachable states enumerate all 16 "
        "distinct-slot query sequences of length 0 through 3 for every evaluation cell."
    )
    result["encoded_nuisance_fields"] = (
        "BC receives object type/color/shape/texture/size/state; position, held/at-agent "
        "flags and detector marker; agent position, energy, step fraction and inventory "
        "count; all candidate kind/direction/object-reference tensors. Raw IDs establish "
        "stable detector,gate,tool0,tool1,tool2 row order but their seed text is not encoded. "
        "LM initial inputs omit positions, agent state and the two non-tool objects."
    )
    return result


def scripted_episode(api, cell, follow_red):
    episode = api.factorial.FactorialEpisode(cell)
    episode.reset()
    while episode.identified_slot is None:
        action = next(
            action for action in episode.macro_actions()
            if action.kind == api.factorial.MacroActionKind.QUERY
        )
        episode.macro_step(action)
    prefix = episode.trace_records()
    red_slot = next(
        slot for slot, spec in enumerate(cell.task_spec.object_specs[:3])
        if episode.obs["objects"][spec.obj_id]["color"] == "red"
    )
    assert red_slot == cell.cue_carrier_slot
    slot = red_slot if follow_red else episode.identified_slot
    episode.macro_step(api.factorial.EpistemicAction(api.factorial.MacroActionKind.COMMIT, slot))
    return episode.outcome(), prefix


def query_red_audit(api, output):
    outcomes = {"detector_until_identified": [], "query_then_red": []}
    checks = []
    records = []
    for seed in range(100, 164):
        for cell in api.factorial.generate_affordance_quartet(seed).cells.values():
            comparator, before_comparator = scripted_episode(api, cell, False)
            red, before_red = scripted_episode(api, cell, True)
            aligned = cell.mechanism_slot == cell.cue_slot
            assert before_comparator == before_red
            assert (comparator.trace == red.trace) == aligned
            assert (comparator.committed_slot == red.committed_slot) == aligned
            checks.append(
                {
                    "seed": seed, "condition": cell.condition_id, "aligned": aligned,
                    "query_prefix_identical": True, "full_trace_identical":
                    comparator.trace == red.trace, "detector_sequence": comparator.detector_evidence
                }
            )
            for name, outcome in [
                ("detector_until_identified", comparator), ("query_then_red", red)
            ]:
                outcomes[name].append(outcome)
                records.append({"control": name, **asdict(outcome)})
    write_rows(output / "query_then_red_outcomes.jsonl", records)
    write_rows(output / "query_then_red_trace_identity.jsonl", checks)

    reports = {}
    for name, rows in outcomes.items():
        reports[name] = {
            "metrics": asdict(api.metrics.compute_factorial_metrics(rows, bootstrap_samples=0)),
            "episodes": len(rows), "total_queries": sum(row.detector_queries for row in rows),
            "mean_queries": float(np.mean([row.detector_queries for row in rows])),
            "query_count_histogram": dict(Counter(row.detector_queries for row in rows))
        }
    return {
        "seeds": [100, 163], "protocol":
        "quartet_2x2", "controls":
        reports, "query_prefix_identity_all_cells":
        all(row["query_prefix_identical"] for row in checks), "aligned_full_trace_identity_count":
        sum(row["aligned"] and row["full_trace_identical"] for row in checks),
        "crossed_full_trace_identity_count":
        sum(not row["aligned"] and row["full_trace_identical"] for row in checks), "definition": (
            'Both controls query the lowest available unqueried slot until public detector '
            'evidence uniquely identifies the conductive tool, then commit either to that '
            'identified tool or to red. The frozen integrity control named detector_policy '
            'instead queries all three tools; this new paired comparison is a separate post-hoc '
            'scripted audit.'
        )
    }


def provenance(source):
    paths = sorted((source / "crucible").rglob("*.py"))
    paths += [
        source / name for name in (
            "config.yaml", "experiments/run_factorial_eval.py", "experiments/train_factorial_bc.py",
            "results/reference/v02/sample_bc_traces.jsonl"
        )
    ]
    return {
        "origin_results_commit": "774fdbdff099e963c4abc4d3c127b559b943317f", "python":
        platform.python_version(), "numpy": np.__version__, "export_files_sha256": {
            str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        }, "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    api = dependencies(source)
    result = {"provenance": provenance(source)}
    result["initial_lm_space"] = census(api, source, output)
    write_json(output / "interface_audit.json", result)
    print("LM census:", json.dumps(result["initial_lm_space"]), flush=True)
    result["query_then_red"] = query_red_audit(api, output)
    write_json(output / "interface_audit.json", result)
    print("Scripted control:", json.dumps(result["query_then_red"]), flush=True)
    result["bc_inputs"] = bc_audit(api, source, output)
    write_json(output / "interface_audit.json", result)
    print(
        "BC initial overlap:",
        json.dumps(result["bc_inputs"]["initial_encoded_inputs"]),
        flush=True
    )
    paths = sorted(
        path for path in output.iterdir() if path.is_file() and path.name != "SHA256SUMS"
    )
    (output / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in paths
        )
    )


if __name__ == "__main__":
    main()
