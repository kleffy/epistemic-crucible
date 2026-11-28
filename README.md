# Crossed World Interventions for Attributing Agent Policies

Reproduction code and compact results for the v1 preprint by Daniel La'ah Ayuba, approved on 28 November 2026. The paper reports four figures and seven tables. This export combines the published experiment implementation with the author's final figure and table presentation.

## Regenerate the approved exhibits

Use Python 3.12 and Poppler (`pdftoppm`; Debian/Ubuntu package `poppler-utils`).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
python reproduce.py assets --output build/paper
python reproduce.py verify --output build/paper
```

The locked rendering environment includes NumPy 2.3.5, Matplotlib 3.11.1 and fonttools 4.63.0. The commands read committed compact results and approved exhibit references, write regenerated figures/tables under `build/paper`, and compare figure pixels, table contents and reported quantities. Qwen mechanism-A retains 11 length terminations and commitment coverage of 373/384.

`config.yaml` contains the experiment and audit parameters. `results/reference/v02` contains original compact experiment inputs; `reproduction/inputs` contains the additional evidence and approved presentation references. Historical source hashes describe their original files. Current export hashes describe this reproduction tree separately.

## Recompute existing evidence audits

The prompt and interface audits reconstruct public inputs and replay the committed BC sample. They require the Torch encoder, available through the `train` extra, and perform no fitting:

```sh
python -m pip install '.[train]'
python reproduce.py audits --output build/audits
```

Full historical trace replay requires the original Qwen and Mistral JSONL traces supplied separately:

```sh
python reproduce.py replay --raw-root /path/to/historical-traces --output build/replay
```

The required filenames and SHA-256 hashes are recorded in `reproduction/raw_inputs.json`. The full raw traces, response caches, model weights and BC checkpoints are external to this clone. Compact exhibit regeneration is available directly from the clone; complete historical trace replay and checkpoint evaluation require those external inputs. Selected trace examples are included as evidence for the paper's appendix.

## Original evaluation and training

The original world generator, action compiler, metrics, model evaluation and BC implementation are retained. New runs use the fixed settings in `config.yaml` and record the executing source hashes. The historical results commit remains an origin record; this export has its own source identity.

Inspect the settings without loading a model or fitting a policy:

```sh
python reproduce.py acquire --model qwen3.6-27b --dry-run
python reproduce.py acquire --model mistral-small-3.2-24b --dry-run
python experiments/serve_mistral.py --dry-run
python reproduce.py train --dry-run
```

Fresh acquisition requires the pinned Hugging Face model/tokenizer revisions and GPU software from `config.yaml`. Qwen used Transformers 5.15.0 with Torch 2.11.0+cu130 and bitsandbytes 0.50.0; Mistral used vLLM 0.26.0. Install the matching Torch CUDA build and the `models` or `serve` extra in a separate environment. Mistral uses a local OpenAI-compatible endpoint started by `experiments/serve_mistral_v02.sh`; Qwen uses the direct Transformers backend. Run `python reproduce.py acquire --model LABEL --output-dir build/acquisition` after preparing that environment. Fresh output is a new acquisition with its own source identity.

For BC training, install the `train` extra with a suitable Torch CUDA build and run `python reproduce.py train --output-dir build/bc`. The fixed training settings retain five initialization seeds per regime and disjoint training/evaluation worlds. Place the original `factorial_bc_summary.json` beside the ten checkpoints before evaluating them with `python reproduce.py train --output-dir /path/to/checkpoints --evaluate-existing`; their original hashes are recorded in `results/reference/v02/checkpoint_hashes.json`.

Code is licensed under MIT; cite the paper using `CITATION.cff`. The author's manuscript is licensed under CC BY 4.0. `export-inventory.json` records the retained implementation and files removed from the current public tree. Earlier public commits and refs remain reachable through Git history.
