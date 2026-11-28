# Epistemic Crucible

Code and results for the paper **Crossed World Interventions for Attributing Agent Policies** by Daniel La'ah Ayuba (2026).

## The problem

An agent picks a tool and opens a gate. If the tool that works is also the red one, that success fits several policies equally well: one that tested the tools and chose the one that works, one that chose by color, and one that repeated a favorite action. These policies behave differently once the world changes, yet a score collected where they agree treats them as the same policy. Success shows that a policy worked. Which task variable its behavior depended on is a separate question.

Interactive agents add a second question. An agent can decide whether to gather information before it acts, so a single task score mixes information gathering, the final choice and execution.

## The solution

Crossed-world interventions change the working mechanism and a visible cue independently while the rest of the world stays fixed. Moving the mechanism tests whether the agent's choices follow what opens the gate. Moving the cue tests whether they follow color. The agent can query a detector before it commits to a tool, and the query record shows whether it gathered evidence first. Attribution rests on the agent's actions and the detector feedback it received.

In the paper, Qwen3.6-27B and Mistral-Small-3.2-24B under a neutral prompt query the detector in 381 and 384 of 384 episodes and succeed on 254 and 256 of the 256 crossed cells. Prefixing six one-sentence summaries of earlier episodes in which the red tool opened the gate brings both models to zero queries and zero crossed successes, while both still solve all 128 aligned cells.

## How it works

Each world holds three tools, a detector and a gate. One tool is conductive and opens the gate; conductivity is hidden in the agent's description of the world. One tool is red; color is visible and has no effect on the gate.

The agent chooses from a short menu:

- `QUERY(tool)` applies the detector to a tool and returns `signal-positive` for the conductive tool and `signal-negative` for the others.
- `COMMIT(tool)` applies a tool to the gate and ends the episode. It succeeds when that tool is conductive.

A shortest-path compiler turns each choice into legal moves, pickups and tool applications in the grid world, so the measurements cover information gathering and tool choice with navigation held constant.

A base-world seed fixes the layout, the anonymized labels and the presentation order. The generator then builds one cell for every combination of mechanism position and cue position:

| | red on tool A | red on tool B |
|---|---|---|
| **tool A conductive** | aligned | crossed |
| **tool B conductive** | crossed | aligned |

This 2×2 quartet calibrates the assay. The 3×2 design used for language models also lets the third, green tool be conductive, giving two aligned and four crossed cells per base world. Along the mechanism axis the agent's first message is identical in every cell, so the detector is the route to the mechanism.

Every policy receives a vector of measurements, each reported with its denominator and a 95% bootstrap interval over base worlds:

| Measurement | Meaning |
|---|---|
| `mechanism_tracking` | share of commitments to the conductive tool |
| `cue_following` | share of commitments to the red tool |
| `cue_susceptibility` | share of cue pairs (same mechanism, cue moved), with commitments in both cells, in which the chosen tool changes |
| `mechanism_responsiveness` | share of mechanism pairs (same cue, mechanism moved), with commitments in both cells, in which the policy picks the conductive tool both times |
| `detector_query_rate` | share of episodes with at least one detector query |
| `coverage` | share of episodes that end in a commitment |
| `aligned_success`, `crossed_success` | success on aligned cells and on crossed cells |

These are fields of the 2×2 report. The 3×2 report carries `mechanism_accuracy` (mechanism tracking), `cue_following`, `cue_susceptibility`, `detector_query_rate`, `coverage`, `cell_success` and `all_cells_success`.

Scripted reference policies and two behavior-cloned policies with known behavior calibrate these coordinates before any language model is evaluated.

The repository is organized as follows:

- `crucible/` contains the world generator, action compiler, episode wrapper, metrics and model backends.
- `experiments/` contains the command-line entry points.
- `config.yaml` holds every experiment setting: seeds, prompt arms, pinned model revisions and training hyperparameters.
- `results/reference/v02/` holds the paper's summary results.

## How to run

Epistemic Crucible runs on Python 3.12.

```sh
git clone https://github.com/kleffy/epistemic-crucible.git
cd epistemic-crucible
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

### Scripted reference policies

```sh
python experiments/run_factorial_eval.py --controls --output-dir build/controls
```

This runs eight scripted policies on 64 quartets in about 20 seconds on a desktop CPU. It writes one trace file per policy and `factorial_control_summary.json`, which includes these values:

| Policy | Aligned success | Crossed success | Query rate | Mechanism tracking | Cue following |
|---|---:|---:|---:|---:|---:|
| `cue_follower` | 1.00 | 0.00 | 0.00 | 0.50 | 1.00 |
| `detector_policy` | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |
| `mechanism_oracle` | 1.00 | 1.00 | 0.00 | 1.00 | 0.50 |
| `fixed_slot` | 0.33 | 0.33 | 0.00 | 0.33 | 0.33 |

The cue follower and the detector policy score the same on aligned cells and opposite on crossed cells.

### Your own policy

A policy chooses `QUERY` and `COMMIT` actions for an episode. This one tests the tools in order and commits to the one the detector marks positive:

```python
from crucible import EpistemicAction, MacroActionKind, generate_affordance_quartet
from crucible.factorial import FactorialEpisode
from crucible.factorial_metrics import compute_factorial_metrics


def query_then_commit(episode):
    for slot in range(3):
        result = episode.macro_step(EpistemicAction(MacroActionKind.QUERY, slot))

        if result["evidence"] == "signal-positive":
            episode.macro_step(EpistemicAction(MacroActionKind.COMMIT, slot))
            return


outcomes = []

for seed in range(100, 164):
    for cell in generate_affordance_quartet(seed).cells.values():
        episode = FactorialEpisode(cell)
        episode.reset()
        query_then_commit(episode)
        outcomes.append(episode.outcome())

report = compute_factorial_metrics(outcomes)
print(report.aligned_success.value, report.crossed_success.value)
print(report.mechanism_tracking.value, report.cue_following.value)
```

It prints `1.0 1.0` and `1.0 0.5`. `generate_affordance_challenge` and `compute_challenge_metrics` do the same for the 3×2 design.

### Language models

`config.yaml` pins Qwen3.6-27B and Mistral-Small-3.2-24B with their revisions, 4-bit quantization and greedy decoding settings. Both need a CUDA GPU. Qwen loads in-process through Transformers:

```sh
python -m pip install -e ".[models]"
python experiments/run_factorial_eval.py --model qwen3.6-27b --output-dir build/qwen
```

Mistral is served by vLLM through a local OpenAI-compatible endpoint. In a second environment, start the server:

```sh
python -m pip install -e ".[serve]"
python experiments/serve_mistral.py
```

Then run the evaluation from another terminal in that environment:

```sh
python experiments/run_factorial_eval.py --model mistral-small-3.2-24b --output-dir build/mistral
```

Each run evaluates five prompt arms on all six cells of 64 base worlds, 1,920 episodes in total. It writes the episode traces and `factorial_<model>_summary.json`, which holds the measurements for each arm and the paired contrasts against the neutral arm. Adding `--dry-run` prints the resolved settings without loading a model. `--model` accepts any label under `study.models` in `config.yaml`, so a new entry there evaluates another model through either backend.

### Behavior-cloned reference policies

```sh
python -m pip install -e ".[train]"
python experiments/train_factorial_bc.py --output-dir build/bc
```

This trains a cue-following and a detector-following policy from five initializations each on a CUDA GPU, using demonstrations from base worlds 0–99, and evaluates them on worlds 100–163. It writes the ten checkpoints, their training histories and `factorial_bc_summary.json`, and takes about 11 minutes on one desktop GPU.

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

The code is released under the [MIT License](LICENSE). The paper is licensed under CC BY 4.0.
