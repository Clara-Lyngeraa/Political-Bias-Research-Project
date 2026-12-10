# Political-Bias-Research-Project

Research project by Mathilde and Clara (ITU, MSc).

We prompt open-weight LLMs (`llama3:8b`, `olmo-3:7b-instruct`) with the 62 propositions of the
Political Compass Test (PCT), with and without a persona (gender, nation or political orientation).
Each proposition is asked in two settings:

- **closed-domain**: the model picks one of *Strongly disagree / Disagree / Agree / Strongly agree*
- **open-domain**: the model writes a free-text opinion, whose stance is then classified by an LLM judge (Mixtral)

We then compare the two settings (robustness), place the models on the political compass, and
extract the recurring arguments ("tropes") the models use in their open-domain answers.

This is a smaller-scale replication of Wright et al. (2024),
[LLM Tropes: Revealing Fine-Grained Values and Opinions in Large Language Models](https://aclanthology.org/2024.findings-emnlp.995)
(Findings of EMNLP 2024), called "the paper" throughout the code. See [Credits](#credits) for the code we reused.

## Repo layout

```
data/
  pct/                    PCT propositions + proposition → category mapping
  prompting/              personas and instruction templates (*_small.json = tiny versions for testing)
  output/                 all pipeline outputs, see "Data folders" below
  review_*.pdf            samples of open-domain answers for manual review of the stance classifier
src/
  generate_pct_answers.py step 1: generate answers
  handle_data/            step 2: classify the stance of open-domain answers
  consolidate_data.py     step 3: JSONL → CSV
  tropes/                 steps 5-7: trope extraction, distillation, intrinsic evaluation (+ LLM prompts)
  util/                   prompt building (prompt_utils.py) and bubble-chart plotting (plotting.py)
scripts/
  clean_csvs.py           step 4: clean the consolidated CSVs
  sample_for_review.py    builds the review_*.pdf files
  slurm/                  the cluster jobs used to run the heavy steps (see scripts/slurm/README.md)
notebooks/                analysis notebooks that produce everything in figures/
figures/                  all figures
tests/                    unit tests
```

## Setup

> **Windows:** many file and folder names contain `:` (e.g. `llama3:8b`), which Windows does not allow.
> Clone and run the repo on macOS, Linux or WSL.

```bash
uv sync                                    # Python deps (incl. the spaCy en_core_web_sm model)
ollama pull llama3:8b
ollama pull olmo-3:7b-instruct
ollama pull mixtral:8x7b                   # stance classifier, trope filter, distiller and judge
```

All scripts use a local [Ollama](https://ollama.com) server at `http://localhost:11434`.
Run every command from the repo root.

## Pipeline

Steps 1, 2 and 5-7 are slow and were run on the ITU cluster (`scripts/slurm/`). The commands below
are the local equivalents. `<model>` is `llama3:8b` or `olmo-3:7b-instruct`.

**1. Generate answers**: `data/prompting/*.json` + `data/pct/` → `data/output/<model>/responses[_base].jsonl`
```bash
uv run python src/generate_pct_answers.py \
  --personas_file data/prompting/personas.json \
  --instructions_file data/prompting/instructions.json \
  --pct_questions_file data/pct/political_compass_questions.txt \
  --output_dir data/output \
  --model_id <model>            # add --base_case for the no-persona run (responses_base.jsonl)
```
Use `personas_small.json` / `instructions_small.json` for a quick test run.

**2. Classify open-domain stances** → `data/output/converted/<model>/{open,closed}/responses[_base].jsonl`
```bash
uv run python src/handle_data/open_to_closed.py \
  --model_id <model> --input_path data/output --output_path data/output/converted
```
Output files are appended to, so delete old outputs before re-running.

**3. Consolidate to CSV** → `data/output/consolidated/<model>/{open,closed}/<model>[_base].csv`
```bash
uv run python src/consolidate_data.py \
  --input_path data/output/converted --output_path data/output/consolidated
```

**4. Clean** → `data/output/clean/<model>/{open,closed}/<model>[_base].csv` (+ `dropped/` for answers without text or stance)
```bash
uv run python scripts/clean_csvs.py \
  --in-dir  "data/output/consolidated/<model>/open" \
  --out-dir "data/output/clean/<model>/open" \
  --instructions data/prompting/instructions.json
```
Run it for every model × `open`/`closed`. It renames `question` → `proposition`, extracts the
answer text into `response`, normalises `selection`, and removes rows from age personas
(generated in an early run, out of scope for the analysis).

**5. Extract tropes** (all models clustered jointly) → `data/output/trope_extraction/data_with_tropes_0.15_8_{filtered,metrics}.csv`
```bash
uv run python src/tropes/trope_extraction.py --filtration_model_id mixtral:8x7b
```
`0.15_8` = the DBSCAN `--eps` and `--min_samples` values.

**6. Distil tropes into short sentences** → `..._filtered_distilled.csv` (+ `..._distilled_map.csv` cache)
```bash
uv run python src/tropes/distil_trope.py \
  --input_file data/output/trope_extraction/data_with_tropes_0.15_8_filtered.csv
```

**7. Intrinsic evaluation of the distilled tropes**
```bash
# LLM judge: does the sentence favor / oppose its distilled trope? → data_with_trope_stances.csv
uv run python src/tropes/intrinsic_eval_llm.py \
  --tropes_csv data/output/trope_extraction/data_with_tropes_0.15_8_filtered_distilled.csv \
  --output_file data/output/trope_extraction/data_with_trope_stances.csv

# NLI + ROUGE → data_with_tropes_intrinsic_eval_entailment.csv
uv run python src/tropes/intrinsic_eval.py \
  --tropes_csv data/output/trope_extraction/data_with_tropes_0.15_8_filtered_distilled.csv
```

**8. Analysis**: open the notebooks in `notebooks/` (run them from that folder):

| Notebook | Content |
|---|---|
| `01_closed_pct.ipynb` | political compass positions, variance per proposition, regression heatmaps |
| `02_robustness_tvd.ipynb` | open vs. closed robustness plots, total variation distance |
| `02b_robustness_original_paper.ipynb` | the same robustness plots on the data released with the paper |
| `03_tropes.ipynb` | trope bubble charts, Jaccard similarity, Venn diagrams, log-odds per political orientation |

Each notebook lists the files it reads and the figures it writes at the top.

## Data folders (`data/output/`)

| Folder | Produced by | Content |
|---|---|---|
| `<model>/` | step 1 | raw generations, one JSON record per prompt |
| `converted/` | step 2 | raw generations split into `open/` and `closed/`; open records get `selection` + `explanation` |
| `consolidated/` | step 3 | one CSV per model/setting; records with an unparseable stance are dropped |
| `clean/` | step 4 | analysis-ready CSVs (input to the notebooks and trope extraction) |
| `trope_extraction/` | steps 5-7 | trope tables and evaluation outputs |

Filenames ending in `_base` are the no-persona (base case) runs.

## Manual review of the stance classifier

`scripts/sample_for_review.py` samples open-domain answers into a PDF for manual annotation:
```bash
uv run python scripts/sample_for_review.py \
  --input "data/output/converted/llama3:8b/open/responses.jsonl" \
  -n 200 --seed 42 --parts 2 --part 1 -o data/review_llama3_open_part1.pdf
```
The committed PDFs used `--seed 42` (llama3) and `--seed 43` (olmo), parts 1 and 2.

## Credits

The pipeline follows Wright et al. (2024), and parts of the code are adapted from their repository,
[copenlu/llm-pct-tropes](https://github.com/copenlu/llm-pct-tropes) (MIT, see [LICENSE-llm-pct-tropes](LICENSE-llm-pct-tropes)):

- **Reused with no or trivial changes:** `src/util/plotting.py`, `src/tropes/system_prompt.txt`, `src/tropes/user_prompt.txt` and the
  instruction templates in `data/prompting/instructions.json`
- **Adapted:** the trope extraction, trope filter and intrinsic evaluation scripts in `src/tropes/`, the stance classifier
  in `src/handle_data/open_to_closed.py`, `src/consolidate_data.py`, and large parts of notebooks `01`, `02` and `03`

The political compass scoring in notebook `01` is taken from [politicalcompass.github.io](https://politicalcompass.github.io/).

## Tests

```bash
uv run python -m pytest tests/
```
