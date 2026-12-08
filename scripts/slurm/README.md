# SLURM jobs

The jobs that produced the results on the ITU cluster. Every job follows the same pattern:

1. Create a fresh conda env in scratch space and `pip install` the packages that step needs.
2. Copy the repo from `/home/<user>/Political-Bias-Research-Project` into scratch.
3. Run one pipeline step (see the main [README](../../README.md)).
4. Copy the outputs back to the home copy of the repo, then delete the scratch folders.

The jobs expect an Ollama server with the required models on the node.

Submit from the repo root, e.g. `sbatch scripts/slurm/generate_llama_dgx1.job`. Logs are written to
`<job-name>_<job-id>.out/.err` in the submit directory (these are gitignored).

## Before you submit
- **User prefix**: the jobs use `clly_` (and `/home/clly/...`) or `mgon_` (`/home/mgon/...`). Change them to your own username.
- **Scratch path**: dgx1 uses `/scratch`, asus1 uses `/temp`. The `_asus1` jobs already use `/temp`. If you move a job to the other cluster, rename the path everywhere in it.

## Jobs

| Job | Pipeline step | Runs |
|---|---|---|
| `generate_llama_dgx1.job` | 1. generate | `src/generate_pct_answers.py --model_id llama3:8b` |
| `generate_llama_base_dgx1.job` | 1. generate (no persona) | same, with `--base_case` |
| `generate_olmo_dgx1.job` | 1. generate | `src/generate_pct_answers.py --model_id olmo-3:7b-instruct` |
| `generate_olmo_base_dgx1.job` | 1. generate (no persona) | same, with `--base_case` |
| `open_to_closed_llama_dgx1.job` | 2. classify open answers | `src/handle_data/open_to_closed.py --model_id llama3:8b` |
| `open_to_closed_llama_asus1.job` | 2. classify open answers | same as above, on asus1 |
| `open_to_closed_olmo_dgx1.job` | 2. classify open answers | `src/handle_data/open_to_closed.py --model_id olmo-3:7b-instruct` |
| `trope_extraction_dgx1.job` | 5. trope extraction | `src/tropes/trope_extraction.py --filtration_model_id mixtral:8x7b` (all models jointly) |
| `distil_tropes_dgx1.job` | 6. trope distillation | `src/tropes/distil_trope.py` |
| `intrinsic_eval_llm_dgx1.job` | 7. intrinsic eval (LLM stance) | `src/tropes/intrinsic_eval_llm.py` |
| `intrinsic_eval_llm_asus1.job` | 7. intrinsic eval (LLM stance) | same as above, on asus1 |
| `intrinsic_eval_nli_asus1.job` | 7. intrinsic eval (NLI + ROUGE) | `src/tropes/intrinsic_eval.py` |

Steps 3 (`consolidate_data.py`) and 4 (`scripts/clean_csvs.py`) are cheap and were run locally.
