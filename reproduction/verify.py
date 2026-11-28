"""Compare public reproduction outputs with the approved author evidence."""

from __future__ import annotations

import hashlib
import subprocess

from reproduction.assets import INPUTS, ROOT, csv_rows, numerical_evidence, read_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def input_hashes():
    manifest = read_json(ROOT / "reproduction/input_manifest.json")
    for name, expected in manifest["files"].items():
        path = INPUTS / name
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"],
            f"Compact evidence changed: {name}"
        )
    for name, expected in manifest["reference_files"].items():
        path = ROOT / name
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"],
            f"Frozen compact result changed: {name}"
        )
    return len(manifest["files"]) + len(manifest["reference_files"])


def raster(path):
    return subprocess.check_output(["pdftoppm", "-singlefile", "-r", "120", "-png", str(path)])


def exhibits(output):
    figures = tables = 0
    for reference in sorted((INPUTS / "approved").iterdir()):
        candidate = output / reference.name
        require(candidate.is_file(), f"Missing exhibit: {candidate}")
        if reference.suffix == ".tex":
            require(
                candidate.read_bytes() == reference.read_bytes(),
                f"Approved table differs: {reference.name}"
            )
            tables += 1
        elif reference.suffix == ".pdf":
            require(
                raster(candidate) == raster(reference),
                f"Approved figure rendering differs: {reference.name}"
            )
            figures += 1
    require((figures, tables) == (4, 7), "Expected four figures and seven tables")
    return {"figures_pixel_identical_at_120_dpi": figures, "tables_byte_identical": tables}


def published_quantities():
    rows = {
        (row["model"], row["prefix"]): row
        for row in csv_rows("round2_trace_audit", "per_arm_query_efficiency.csv")
    }
    qwen = rows["qwen", "mechanism_a"]
    require(
        (int(qwen["length_terminations"]), int(qwen["commitments"])) == (11, 373),
        "Qwen mechanism-A termination/coverage count changed"
    )
    require(int(qwen["stratum_episodes"]) == 384, "Arm denominator changed")
    expected_queries = {
        ("mistral", "neutral"): (864, 224), ("mistral", "mechanism_a"): (642, 12),
        ("mistral", "mechanism_b"): (645, 5), ("qwen", "neutral"): (636, 1),
        ("qwen", "mechanism_a"): (623, 0), ("qwen", "mechanism_b"): (640, 0)
    }
    for key, expected in expected_queries.items():
        row = rows[key]
        actual = int(row["query_total"]), int(row["queries_after_identification"])
        require(actual == expected, f"Query totals changed: {key}")

    prompt = read_json(INPUTS / "prompt_audit/prompt_audit.json")
    for report in prompt["initial_input_counts"]["stages"]["confirmatory"].values():
        require(report["distinct_full_initial_inputs"] == 116, "Initial input count changed")
    overlap = prompt["initial_input_counts"]["overlaps"]["neutral"]
    require(
        tuple(
            len(overlap[key])
            for key in ("base_pilot_overlap", "ceiling_pilot_overlap", "union_overlap")
        ) == (8, 6, 14), "Pilot overlap changed"
    )
    interface = read_json(INPUTS / "interface_audit/interface_audit.json")
    require(
        interface["initial_lm_space"]["distinct_initial_messages_per_fixed_prefix"] == 360,
        "Interface support changed"
    )
    encoded = interface["bc_inputs"]["initial_encoded_inputs"]
    require(
        tuple(
            encoded[key] for key in (
                "train_distinct", "evaluation_distinct", "distinct_overlap",
                "evaluation_rows_in_train"
            )
        ) == (176, 116, 30, 68), "Encoded BC overlap changed"
    )
    return {
        "qwen_mechanism_a_length_terminations": 11, "commitments": 373, "episodes_per_arm": 384,
        "prompt_support": 360, "confirmed": True
    }


def compare_report(actual_path, reference_path, ignored=()):
    actual, reference = read_json(actual_path), read_json(reference_path)
    for key, value in reference.items():
        if key in ignored:
            continue
        require(actual[key] == value, f"Scientific report changed: {actual_path.name}:{key}")


def audit_outputs(output):
    compare_report(
        output / "prompt_audit/prompt_audit.json", INPUTS / "prompt_audit/prompt_audit.json",
        ("provenance", "raw_confirmation")
    )
    compare_report(
        output / "interface_audit/interface_audit.json",
        INPUTS / "interface_audit/interface_audit.json", ("provenance", )
    )
    return {"prompt_and_interface_scientific_fields": "identical"}


def replay_outputs(output):
    groups = {
        "trace_audit": [
            "per_arm_evidence_use.csv", "mistral_negative_red_decisions.csv",
            "qwen_length_responses.json", "public_trace_examples.jsonl",
            "public_trace_examples_manifest.json"
        ],
        "round2_trace_audit": [
            "per_arm_query_efficiency.csv", "world_class_by_model_prefix.csv",
            "mechanism_a_failure_input_groups.csv"
        ],
    }
    for group, names in groups.items():
        for name in names:
            require(
                (output / group / name).read_bytes() == (INPUTS / group / name).read_bytes(),
                f"Historical raw replay differs: {group}/{name}"
            )
    compare_report(
        output / "trace_audit/trace_audit.json", INPUTS / "trace_audit/trace_audit.json",
        ("source_code_verification", "audit_script_sha256")
    )
    compare_report(
        output / "round2_trace_audit/trace_layout_audit.json",
        INPUTS / "round2_trace_audit/trace_layout_audit.json", ("code", "script_sha256")
    )
    return {
        "episodes": 3840, "decision_inputs": 7890, "scientific_outputs": "identical", "raw_access":
        "externally supplied hash-verified historical files"
    }


def generated_evidence(output):
    quantities_path = output / "paper_quantities.json"
    require(quantities_path.is_file(), "Missing generated paper_quantities.json")
    require(
        read_json(quantities_path) == numerical_evidence(ROOT),
        "Generated paper quantities differ from retained scientific evidence"
    )

    expected_names = {path.name for path in (INPUTS / "approved").iterdir()}
    expected_names.update(
        name.replace(".pdf", ".svg") for name in tuple(expected_names) if name.endswith(".pdf")
    )
    expected_names.add("paper_quantities.json")
    entries = [line.split("  ", 1) for line in (output / "SHA256SUMS").read_text().splitlines()]
    names = [name for _, name in entries]
    require(
        set(names) == expected_names and len(names) == len(expected_names),
        "Generated manifest does not cover exactly the published exhibit outputs"
    )
    for digest, name in entries:
        require(
            hashlib.sha256((output / name).read_bytes()).hexdigest() == digest,
            f"Generated output checksum differs: {name}"
        )
    return {"generated_quantities": "identical", "generated_checksums_checked": len(entries)}


def verify(output):
    return {
        "compact_input_hashes_checked": input_hashes(), **exhibits(output),
        **generated_evidence(output), "quantities": published_quantities()
    }
