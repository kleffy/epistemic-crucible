"""Regenerate approved figures, tables and numerical evidence from compact inputs."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments import build_submission_assets as builder
from reproduction import author_figures

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "reproduction/inputs"


def read_json(path):
    return json.loads(path.read_text())


def csv_rows(group, name):
    with (INPUTS / group / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def approved(name):
    return (INPUTS / "approved" / name).read_text()


def fill_rows(name, rows):
    template = approved(name)
    prefix, remainder = template.split("\\midrule\n", 1)
    _, suffix = remainder.split("\\bottomrule", 1)
    return prefix + "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule" + suffix


def latex_row(cells):
    return " & ".join(str(value) for value in cells) + r" \\"


def arm_label(arm):
    return {
        "neutral": "N", "cue_a": "$C_A$", "cue_b": "$C_B$", "mechanism_a": "$M_A$", "mechanism_b":
        "$M_B$"
    }[arm]


def evidence_table():
    efficiency = {
        (row["model"], row["prefix"]): row
        for row in csv_rows("round2_trace_audit", "per_arm_query_efficiency.csv")
    }
    rows = []
    for row in csv_rows("trace_audit", "per_arm_evidence_use.csv"):
        n = row["episodes"]
        denominator = row["evidence_consistency_denominator"]
        consistent = (
            f'{row["evidence_consistent_commitments"]}/{denominator}' if int(denominator) else "--"
        )
        first = (
            f'{row["first_query_red"]}/{row["first_query_denominator"]}'
            if int(row["first_query_denominator"]) else "--"
        )
        post_id = efficiency[row["model"], row["arm"]]["queries_after_identification"]
        rows.append(
            latex_row(
                [
                    row["model"].capitalize(),
                    arm_label(row["arm"]), f'{float(row["mean_unique_queries"]):.3f}', post_id,
                    f'{row["identified_episodes"]}/{n}', consistent,
                    row["unresolved_evidence_commitments"], first
                ]
            )
        )
    return fill_rows("table5_evidence_audit.tex", rows)


def negative_red_table():
    decisions = csv_rows("trace_audit", "mistral_negative_red_decisions.csv")
    counts = Counter(row["classification"] for row in decisions)
    groups = {row["prompt_hash"]: row["classification"] for row in decisions}
    unique = Counter(groups.values())
    rows = [
        latex_row([label, counts[key], unique[key]]) for key, label in (
            ("query_again", "Query another tool"), ("commit_red", "Commit to red"),
            ("commit_other", "Commit to another tool"), ("invalid", "Invalid response")
        )
    ]
    rows += [r"\midrule", latex_row(["Total eligible", len(decisions), len(groups)])]
    return fill_rows("table6_negative_red.tex", rows)


def layout_table():
    rows = []
    previous = None
    for row in csv_rows("round2_trace_audit", "world_class_by_model_prefix.csv"):
        if row["prefix"] in ("cue_a", "cue_b"):
            continue
        if previous is not None and previous != row["model"]:
            rows.append(r"\midrule")
        previous = row["model"]
        rows.append(
            latex_row(
                [
                    row["model"].capitalize(),
                    arm_label(row["prefix"]), row["green_shape"], row["stratum_episodes"],
                    row["correct_commitments"], row["length_terminations"],
                    row["unresolved_commitments"], f'{float(row["mean_queries_per_episode"]):.3f}'
                ]
            )
        )
    return fill_rows("table7_layout_audit.tex", rows)


def original_tables(inputs, integrity, bc):
    table1 = builder._table_1(integrity).replace(
        r"\begin{tabular}{lrl}", "\\setlength{\\tabcolsep}{4pt}\n  "
        r"\begin{tabular}{@{}p{0.31\linewidth}p{0.28\linewidth}p{0.35\linewidth}@{}}"
    )
    table1 = table1.replace(
        "Scripted policy calibration & all reference policies & exact coordinates",
        "Deterministic scripted controls & 5 policies + abstainer & "
        "Expected coordinates and abstention behavior verified"
    )
    table2 = builder._table_2(bc).replace(
        "Held-out construct validation on base seeds", "Calibration on evaluation base seeds"
    )
    table4 = builder._table_4(inputs).replace("Model & Pool &", "Model & Prefix &").replace(
        "Paired arm-minus-neutral contrasts for the two fixed cue and mechanism\n"
        "  pools, reported separately.",
        "Paired arm-minus-neutral contrasts for the two cue-summary orderings\n"
        "  and two fixed mechanism-summary prefixes, reported separately."
    )
    return {
        "table1_integrity.tex": table1, "table2_bc.tex": table2, "table3_confirmatory.tex":
        builder._table_3(inputs), "table4_contrasts.tex": table4
    }


def numerical_evidence(root):
    return {
        "confirmatory":
        read_json(root / "results/reference/v02/confirmatory/manuscript_inputs.json"),
        "integrity": read_json(root / "results/reference/v02/integrity_report.json"),
        "behavior_cloning": read_json(root / "results/reference/v02/factorial_bc_summary.json"),
        "prompt_audit": read_json(INPUTS / "prompt_audit/prompt_audit.json"),
        "interface_audit": read_json(INPUTS / "interface_audit/interface_audit.json"),
        "evidence_use": csv_rows("trace_audit", "per_arm_evidence_use.csv"),
        "negative_red_decisions": csv_rows("trace_audit", "mistral_negative_red_decisions.csv"),
        "query_efficiency": csv_rows("round2_trace_audit", "per_arm_query_efficiency.csv"),
        "layout": csv_rows("round2_trace_audit", "world_class_by_model_prefix.csv"),
        "gpt_oss_exclusion":
        read_json(root / "results/reference/v02/gpt_oss_serving_preflight.json"),
    }


def build(output, root=ROOT):
    from crucible import factorial
    from crucible.viz import render_factorial_world

    output.mkdir(parents=True, exist_ok=True)
    evidence = numerical_evidence(root)
    tables = original_tables(
        evidence["confirmatory"], evidence["integrity"], evidence["behavior_cloning"]
    )
    tables.update(
        {
            "table5_evidence_audit.tex": evidence_table(), "table6_negative_red.tex":
            negative_red_table(), "table7_layout_audit.tex": layout_table()
        }
    )
    for name, contents in tables.items():
        (output / name).write_text(contents.rstrip() + "\n")

    author_figures.figure_world(builder, factorial, render_factorial_world, output)
    author_figures.figure_calibration(builder, author_figures.calibration_points(root), output)
    builder._figure_2(output)
    builder._figure_4(output, evidence["confirmatory"])
    (output
     / "paper_quantities.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    names = list(tables) + [
        f"{name}.{suffix}" for name in (
            "figure1_factorial_world", "figure2_crossed_designs", "figure3_attribution_calibration",
            "figure4_prompt_profiles"
        ) for suffix in ("pdf", "svg")
    ]
    names.append("paper_quantities.json")
    manifest = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in sorted(names)
    }
    (output
     / "SHA256SUMS").write_text("".join(f"{sha}  {name}\n" for name, sha in manifest.items()))
    return {"figures": 4, "tables": 7, "output": str(output)}
