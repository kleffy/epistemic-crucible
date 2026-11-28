#!/usr/bin/env python3
"""Reproduce the approved v1 exhibits or replay externally retained historical traces."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_script(name, *arguments):
    subprocess.run(
        [sys.executable, str(ROOT / "reproduction" / name), *map(str, arguments)],
        check=True,
        cwd=ROOT
    )


def evidence_audits(output):
    from reproduction.verify import audit_outputs, input_hashes

    input_hashes()
    for module, group in (("prompts.py", "prompt_audit"), ("interface.py", "interface_audit")):
        run_script(module, "--source", ROOT, "--output", output / group)
    return audit_outputs(output)


def historical_replay(output, raw_root):
    from reproduction.verify import input_hashes, replay_outputs

    input_hashes()
    run_script("traces.py", "--raw-root", raw_root, "--output", output / "trace_audit")
    run_script(
        "layout.py", "--raw-root", raw_root, "--code-root", ROOT, "--output",
        output / "round2_trace_audit"
    )
    return replay_outputs(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("assets", "verify", "audits", "replay"):
        part = sub.add_parser(command)
        part.add_argument("--output", type=Path, default=ROOT / "build/reproduction")
        if command == "replay":
            part.add_argument("--raw-root", type=Path, required=True)
    for command in ("acquire", "train"):
        sub.add_parser(command, add_help=False)
    args, remaining = parser.parse_known_args()

    if args.command in ("acquire", "train"):
        name = "run_factorial_eval.py" if args.command == "acquire" else "train_factorial_bc.py"
        subprocess.run(
            [sys.executable, str(ROOT / "experiments" / name), *remaining], check=True, cwd=ROOT
        )
        return
    if remaining:
        parser.error("unrecognized arguments: " + " ".join(remaining))

    output = args.output.resolve()
    if args.command == "assets":
        from reproduction.assets import build
        from reproduction.verify import input_hashes

        input_hashes()
        result = build(output)
    elif args.command == "verify":
        from reproduction.verify import verify

        result = verify(output)
    elif args.command == "audits":
        result = evidence_audits(output)
    else:
        result = historical_replay(output, args.raw_root.resolve())
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{args.command}-verification.json"
     ).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
