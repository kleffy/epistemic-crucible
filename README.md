# Epistemic Crucible

An evaluation environment for testing how tool-using agents gather evidence and choose actions.

## The problem

AI safety evaluations need to make clear what passing a test tells us about an agent. When the tool that opens a gate is also red, success can come from testing the tools, following color or repeating a favorite action. These policies look alike until the mechanism and the cue come apart.

## The solution

Epistemic Crucible separates these explanations with crossed-world interventions, which move the working mechanism and a visible cue independently while keeping the rest of the world fixed. Comparing choices across these worlds reveals whether behavior follows the mechanism, the cue or a fixed preference. Detector queries record how the agent gathers evidence before committing.

## How it works

Each grid world contains three tools, a detector and a gate. One tool is conductive and opens the gate; the agent sees the tools' colors but learns conductivity through the detector.

- `QUERY(tool)` tests a tool and returns `signal-positive` or `signal-negative`.
- `COMMIT(tool)` applies a tool to the gate and ends the episode.

A shortest-path compiler turns these choices into legal navigation and tool actions. The generator crosses mechanism and cue positions in a 2×2 or 3×2 design. The measurements track tool choice, response to each intervention, detector use, commitment coverage and success. Scripted and behavior-cloned policies provide reference behaviors.

## How to run

Epistemic Crucible runs on Python 3.12.

```sh
git clone https://github.com/kleffy/epistemic-crucible.git
cd epistemic-crucible
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

The scripted policies run on CPU.

```sh
python experiments/run_factorial_eval.py --controls --output-dir build/controls
```

`config.yaml` sets the seeds, prompt arms, model revisions, inference settings and training parameters. Each entry point accepts `--config PATH`; add `--dry-run` to inspect its settings before execution.

### Language models

The configured models use 4-bit quantization on a CUDA GPU. Qwen runs through Transformers.

```sh
python -m pip install -e ".[models]"
python experiments/run_factorial_eval.py --model qwen3.6-27b --output-dir build/qwen
```

Mistral runs behind a local vLLM server in its own environment.

```sh
python3.12 -m venv .venv-serve
. .venv-serve/bin/activate
python -m pip install -e ".[serve]"
python experiments/serve_mistral.py
```

Once the server is up, the evaluation runs from another terminal in that environment.

```sh
. .venv-serve/bin/activate
python experiments/run_factorial_eval.py --model mistral-small-3.2-24b --output-dir build/mistral
```

### Behavior-cloned policies

The cue-following and detector-following policies train on a CUDA GPU.

```sh
python -m pip install -e ".[train]"
python experiments/train_factorial_bc.py --output-dir build/bc
```

## Citation

```bibtex
@misc{ayuba2026crossed,
  title  = {Crossed World Interventions for Attributing Agent Policies},
  author = {Ayuba, Daniel La'ah},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/kleffy/epistemic-crucible}
}
```

## License

The code is released under the [MIT License](LICENSE).
