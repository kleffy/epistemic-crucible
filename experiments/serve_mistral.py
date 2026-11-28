"""Launch the pinned Mistral server using the published study parameters."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from urllib.parse import urlparse

import yaml


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    study = yaml.safe_load(args.config.read_text())["study"]
    model = next(item for item in study["models"] if item["serving"]["backend"] == "openai")
    serving = model["serving"]
    endpoint = urlparse(study["base_url"])
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model["id"]]
    options = {
        "revision": model["revision"],
        "tokenizer-revision": model["tokenizer_revision"],
        "served-model-name": model["id"],
        "host": endpoint.hostname,
        "port": endpoint.port,
        "tokenizer-mode": serving["tokenizer_mode"],
        "dtype": serving["dtype"],
        "quantization": serving["load_format"],
        "load-format": serving["load_format"],
        "generation-config": serving["generation_config"],
        "max-model-len": serving["max_model_len"],
        "max-num-seqs": serving["max_num_seqs"],
        "gpu-memory-utilization": serving["gpu_memory_utilization"],
        "seed": serving["engine_seed"],
    }
    for key, value in options.items():
        command.extend(["--" + key, str(value)])
    command.extend(["--ignore-patterns", *serving["ignore_patterns"]])
    for key in ("language_model_only", "enforce_eager", "chunked_prefill"):
        if serving[key]:
            command.append(
                "--"
                + ("enable-chunked-prefill" if key == "chunked_prefill" else key.replace("_", "-"))
            )
    for key in ("prefix_caching", "async_scheduling"):
        if not serving[key]:
            command.append(
                "--no-"
                + ("enable-prefix-caching" if key == "prefix_caching" else "async-scheduling")
            )

    if args.dry_run:
        print(shlex.join(command))
        return
    environment = os.environ.copy()
    environment.update({key: str(value) for key, value in serving["environment"].items()})
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment["PATH"]
    os.execvpe(command[0], command, environment)


if __name__ == "__main__":
    main()
