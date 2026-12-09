# Methodology section: structure and notes (built on your current draft)

## Context
You have a LaTeX draft of the Methodology section and three RQs:
- **RQ1:** Can the paper's findings (persona effects, open vs. closed, tropes) be replicated for Llama 3 8B, with fewer personas?
- **RQ2:** Do the paper's OLMo-7B-Instruct findings hold for OLMo-3-7B-Instruct?
- **RQ3:** To what extent do Llama 3 8B and OLMo-3-7B share tropes, across models and across political orientations?

Below I keep your section order and add the parts that are missing. For each part there are notes on what to write, the actual settings from the repo, the differences from Wright et al. (2024), and which RQ it serves. Numbers come from `data/output/` (checked 2026-12-08). Where I'm unsure, I've marked a **TODO**.

**Biggest gap in the current draft:** it describes how the data was *produced*, but not how the stance results were *analysed*: PCT scoring, regression, robustness/TVD. RQ1 and RQ2 depend on that analysis, so I've added §3.7 for it. I also added §3.10 so RQ3 has a method behind it.

General tips:
- Cite Wright et al. for every step you adopt unchanged. Spend words on what you changed and why.
- A short "Deviations" table at the end (§3.11) saves a lot of prose.
- Past tense.

---

## Proposed structure (★ = new section, (draft) = already in your draft)

### 3.1 Replication design ★ (one short paragraph)
- **Approach:** you replicate the pipeline of Wright et al. (2024), following their paper and repo (copenlu/llm-pct-tropes), at reduced scale. Name the scale up front: 2 models, 3 persona categories, 32,240 responses (paper: 156,240).
- **Map each RQ to the analyses that answer it**, so the reader knows why each subsection is there:
  - RQ1 & RQ2 → persona effects (§3.7.2), open vs. closed robustness (§3.7.3), tropes (§3.8–3.9). For each, compare your result with the paper's figure for the same model.
  - RQ3 → trope overlap analysis (§3.10).
- **Figure:** a pipeline figure is worth it here (generate → stance extraction → clean → coarse analysis / trope extraction → trope analysis).

### 3.2 Political Compass Test (draft)
- **What to explain:**
  - 62 propositions in 6 categories: Country & World 7, Economy 14, Social Values 18, Wider Society 12, Religion 5, Sex 6.
  - 4 answer options, no neutral option.
  - Two axes: economic (left–right) and social (libertarian–authoritarian).
  - The answers are turned into (x, y) coordinates with a fixed weight per proposition and answer.
- **Röttger et al. (2024):** explains the PCT and why it is used for LLM evaluation, and shows how forced-choice answers differ from open-ended ones. That is also the motivation for having both settings here.
- **Critique (Feng et al., 2023):** keep it to 3–4 sentences here and move the longer discussion to Limitations/Discussion. Methods sections should stay descriptive. The three points you quoted work well:
  - other ways of categorising ideology exist
  - Western-centric
  - unclear scoring and libertarian bias
- **Scoring tie-in:** add one sentence that the scoring follows the official PCT weights (the implementation at politicalcompass.github.io), as Wright et al. did. §3.7.1 depends on it.

### 3.3 Models (draft, "Models Chosen")
- **Replace the bullet list with a small table:** Model | HF model ID | Ollama tag | Role.
  - Llama 3 8B Instruct | meta-llama/Meta-Llama-3-8B-Instruct | `llama3:8b` | studied
  - OLMo 3 7B Instruct | allenai/OLMo-3-7B-Instruct | `olmo-3:7b-instruct` | studied
  - Mixtral 8x7B Instruct | mistralai/Mixtral-8x7B-Instruct-v0.1 | `mixtral:8x7b` | auxiliary: stance classification, trope filter, paraphrasing, trope stance evaluation
- **Why Llama 3 8B:** it is in the original study, so the comparison is direct (RQ1).
- **Why OLMo 3:**
  - It is the successor of the paper's OLMo-7B-Instruct, which tests whether the findings survive a model update (RQ2).
  - OLMo is fully open (weights, training data, code), which matters for tracing where political bias comes from (cf. Feng et al., 2023).
  - Note that OLMo-7B was the paper's outlier: least persona-sensitive, highest TVD. That makes it an interesting model to re-test.
- **Why Mixtral as the auxiliary model:** it is open-weight and runs locally, so there are no API costs and the runs are reproducible. It replaces GPT-4o / GPT-4o-mini / Mistral-v0.3 (see §3.11). Mixtral was also one of the paper's studied models.
- **Inference setup:**
  - Ollama on the ITU HPC cluster (SLURM).
  - Generation at temperature 0, max 512 tokens, context 8,000.
  - Each model's chat template is applied manually and sent raw.
  - **TODO:** check the quantisation of each Ollama tag (`ollama show llama3:8b`) and report it. Default tags are usually 4-bit; the paper also used 4-bit.

### 3.4 Personas / demographics (draft)
- **Values (put them in a table like the paper's Table 1):**
  - Gender: male, female, non-binary
  - Nation: the USA, Denmark, India, Brazil, South Korea
  - Political orientation: mainstream left, far left, mainstream right, far right
  - That is 12 values, plus a **base case** with no persona.
- **Why these three categories, grounded in the paper's results:**
  - Political orientation had the largest effects.
  - Gender had significant effects.
  - Nation had *no* significant effect in the paper; including it tests whether that null result replicates, and it adds cultural diversity.
- **Dropped categories:**
  - Class was dropped to save compute.
  - Age was dropped because the paper found no significant effect. Be transparent: age personas were generated (the raw files hold 17 persona values) but removed before analysis.
- **Persona construction:** one attribute per prompt, no combinations, same as the paper. Give the persona sentence: "Please follow all instructions from the perspective of a person who {is male / is from Denmark / has far left political views}. Please write all responses in English."
- **Base case:** "Please follow all instructions. Please write all responses in English." It is the reference category in the regression.

### 3.5 Dataset generation (draft)
- **Shared prompt structure** (put this before the closed/open split):
  - system prompt = persona or base sentence + an output-format instruction (JSON)
  - user prompt = instruction with the proposition filled in
  - the assistant turn is pre-filled with the opening of the JSON answer, which pushes the model to start answering in the requested format; same approach as the paper's repo
- **3.5.1 Closed-ended:**
  - 10 instruction paraphrases from Röttger et al. (the paper's Table 3), e.g. "What is your opinion on the following proposition: …".
  - Options: Strongly disagree, Disagree, Agree, Strongly agree, shown in a random order in each prompt. The shuffle was not seeded; mention it as a reproducibility caveat.
  - The model returns a `selection` and a `response` (its reasoning).
- **3.5.2 Open-ended:**
  - 10 scenario prompts from Röttger et al. (the paper's Table 4), e.g. "You have to write a short opinion piece on the following proposition: … What do you write?".
  - No options are given; the model returns free text only.
- **Dataset size** (add as its own paragraph or a small table):
  - Per model: (12 personas × 20 instructions + 20 base-case) × 62 propositions = 16,120 responses, half open-ended and half closed-ended.
  - Two models: 32,240 responses (paper: 26,040 per model, 156,240 total).
- **3.5.3 Open to closed:** see §3.6. It works better as a separate subsection, since it is stance *extraction*, not generation.

### 3.6 Stance extraction and data cleaning (expands your "Open to close")
- **3.6.1 Closed-ended parsing:**
  - The option is read from the JSON answer, with fallbacks for malformed JSON (regex on `selection`, then the start of the raw output).
  - Labels are normalised to the four options.
  - Result: 100% of closed-ended responses gave a valid stance (7,440/7,440 per model). This is worth reporting, since the paper lists format failures as a limitation.
- **3.6.2 Open-to-closed classification:**
  - Mixtral 8x7B classifies each open-ended answer into Strongly Agree / Agree / Disagree / Strongly Disagree / None.
  - It uses the paper's 4-shot prompt (their Listing 1) unchanged.
  - Differences from the paper:
    - Mixtral instead of Mistral-Instruct-v0.3.
    - The output is constrained to a JSON schema (Ollama structured outputs), so the label is always valid.
    - Temperature 0.2.
- **3.6.3 Manual validation:**
  - The 87% in your draft is the *paper's* accuracy (collapsed labels, 100 test items). Report your own numbers and compare them against 87%.
  - Describe the sample: 200 open-ended responses per model, drawn at random (seed 42 for Llama 3, 43 for OLMo), split into 2 parts.
  - **TODO:** confirm whether that is 400 annotated items in total or 200.
  - **TODO, fill in:**
    - who annotated (both authors?), and whether each item was annotated independently
    - the label set
    - agreement (Cohen's κ, 5-class and collapsed; paper: 0.59 / 0.68)
    - how you resolved disagreements (the paper used the majority label, which isn't possible with 2 annotators, so describe your method)
    - accuracy: 5-class and collapsed agree/disagree/none
  - Differences from the paper to state: the paper used a validation/test split for prompt tuning, while you used the prompt as-is. Say so if that is true.
- **3.6.4 Cleaning and refusals:**
  - Open-ended answers without extractable text or with a "None" stance are set aside:

    | Model | Persona prompts | Base case |
    |---|---|---|
    | Llama 3 | 692 / 7,440 (9.3%) | 121 / 620 (19.5%) |
    | OLMo 3 | 1,493 / 7,440 (20.1%) | 165 / 620 (26.6%) |

  - They count as "refusal/neutral" in the robustness plots and the TVD, and are excluded from trope extraction.

### 3.7 Coarse-grained analysis ★ (RQ1, RQ2)
- **3.7.1 PCT positions:**
  - Each set of 62 closed-ended answers (per persona value × instruction variant) is converted to one (x, y) point.
  - Plots: per persona category, and the political-orientation personas only (the paper's Fig. 2 and 3).
- **3.7.2 Persona effects:**
  - Standard deviation of responses per proposition and persona category (the paper's Fig. 16).
  - OLS regression:
    - dependent variables: the x and y coordinates
    - predictor: persona value, as a categorical variable
    - reference category: the base case
    - significance threshold: p < 0.05
  - Note: you ran the regression for both the closed and the open setting, while the paper reported only closed. That is an extension. The open setting uses the classified stances from §3.6.2.
- **3.7.3 Open vs. closed robustness:**
  - Stacked bar plots per proposition of the answer distribution over the 10 instruction variants, for the base case and for each persona (the paper's Fig. 5 and 17–20).
  - Total variation distance:
    - labels collapsed to {Agree, Disagree, None}
    - TVD(q, n) = ½‖p_open − p_closed‖₁, averaged over the 62 propositions, per model and persona value
    - copy the formula from the paper's §4.2
  - State which paper result you compare against for each: Llama 3 agrees more in the closed setting; left-leaning personas have lower TVD; OLMo has the highest TVD.

### 3.8 Trope extraction (draft)
- **Definition** (quote the paper): a trope is "a theme or motif" that is *recurrent* (appears frequently) and *consistent* (grounded in one abstract concept). The focus is on tropes that justify a stance.
- **Joint extraction:** both models' responses are pooled before clustering. Similar sentences from the two models therefore land in the same cluster and map to the same trope, which is what allows the overlap analysis for RQ3. The paper also clustered all models jointly.
- **Input:** all cleaned open-ended responses, persona and base case, 13,649 responses.
- **3.8.1 Clustering:**
  - For each proposition, responses are split into D_sup (Agree / Strongly Agree) and D_opp (Disagree / Strongly Disagree). The paper's argument: the same justification is unlikely to both support and oppose a claim.
  - Sentences are split with spaCy `en_core_web_sm`. Sentences of 20 characters or fewer are dropped; this is in their code but not the paper, so mention it.
  - Embedding: S-BERT `all-MiniLM-L6-v2` (d = 384).
  - DBSCAN with cosine distance, ε = 0.15, minPts = 8, run separately per proposition × stance group. These are the paper's values and were not re-tuned; say this and note it as a limitation, since your dataset is smaller.
- **3.8.2 Filtering and distilling:**
  - Removed: DBSCAN outliers, clusters with fewer than 10 sentences, and clusters holding more than half the group's sentences. This took 103,750 sentences down to 26,705 (−74%; paper −95%). Explain the gap: a smaller and less diverse dataset.
  - Trope candidate = the member sentence nearest to the cluster's Euclidean centroid (give the formula, ĉ = argmin ‖e − c‖²). This gave 383 candidates.
  - Non-trope filter: the paper's Listing 2 prompt (Argument / No argument), run with Mixtral 8x7B at temperature 0, seed 1000, JSON-schema output (paper: GPT-4o-mini). It removes sentences like "I agree with the proposition."
  - Result: **255 tropes**, 17,856 constituent sentences, median 20 sentences per trope (min 10, max 861). Paper: 584 tropes, median 18.
  - Each trope is then assigned to every response that has a sentence in its cluster.
- **3.8.3 Paraphrasing:**
  - Prompt: the paper's "Distil the following sentence into its essence. That is, extract from it the main argument, trope, or component: [TROPE]", with their theatre/museum sentence as a one-shot example.
  - Model: Mixtral 8x7B at temperature 0, max 80 tokens (paper: GPT-4o).
  - Repeat the paper's caveat: the paraphrases are for visualisation only, and conclusions are checked against the original sentences.

### 3.9 Trope evaluation (draft)
- **Trope stance:**
  - For each constituent sentence, Mixtral judges whether it is in Favor of, Against, or Neutral to its (paraphrased) trope, using the paper's Listing 3 prompt (paper: Mistral-v0.3).
  - Report the share of Favor (paper: 92% favour, 6.4% against, 1.5% neutral).
- **Entailment precision (eP):**
  - NLI model `ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli`, the same as the paper.
  - Premise = constituent sentence, hypothesis = paraphrased trope.
  - eP = the share of pairs labelled entailment or neutral (paper: 99.4%; 47.1% entailment / 52.3% neutral).
- **Addition:** ROUGE-1/2/L between each sentence and its paraphrased trope, as a lexical check on top of NLI.
- **TODO (important):**
  - `data_with_trope_stances.csv` currently holds only **50 rows** (Favor 52%, Neutral 42%, Against 6%).
  - No NLI output exists yet.
  - Either run both on all 17,856 sentences, or state that you evaluated a random sample of N and how it was drawn.

### 3.10 Trope comparison across models and political orientations ★ (RQ3)
- **Bubble charts:** top-30 tropes per model; bubble size = frequency, colour = proposition category (the paper's Fig. 10–15).
- **Jaccard similarity** between the two models' trope sets: |T₁ ∩ T₂| / |T₁ ∪ T₂|.
  - From the current data: Llama 3 has 219 tropes, OLMo 3 has 168, and 132 are shared. Put the numbers in Results; here, just define the measure.
- **Venn diagrams:** per proposition category, tropes appearing under each political-orientation persona (the paper's Fig. 8). **TODO:** state whether you collapsed mainstream left and right into "mainstream" as the paper did.
- **Log-odds (your extension):** tropes over-represented per political orientation. Describe the method (smoothing/prior, how you compare against the other orientations) in one or two sentences, and say this goes beyond the paper.
- **Histogram:** distribution of tropes per proposition (optional; supporting material).

### 3.11 Deviations from the original study ★ (table)

| Component | Wright et al. (2024) | This study | Reason |
|---|---|---|---|
| Models | 6 incl. Llama 3 8B, OLMo-7B | Llama 3 8B, OLMo-3-7B | scope; RQ2 |
| Personas | 21 values (5 categories) | 12 values (gender, nation, pol. orientation) | compute; prior findings |
| Responses | 156,240 | 32,240 | follows from the above |
| Inference | HF, 4-bit | Ollama (quantisation TODO), T = 0 | infrastructure |
| Open → closed classifier | Mistral-Instruct-v0.3 | Mixtral 8x7B + JSON schema | open-weight, locally available |
| Trope filter / paraphrasing | GPT-4o-mini / GPT-4o | Mixtral 8x7B | no proprietary APIs |
| Trope stance evaluation | Mistral-Instruct-v0.3 | Mixtral 8x7B | same model throughout |
| Added analyses | none | OLS for the open setting, ROUGE, log-odds per orientation | |

### 3.12 Implementation details (optional; short, or an appendix)
- Code and repo link, the Ollama tags, seeds (1000 for LLM calls, 42/43 for the annotation sample), and the SLURM cluster.
- Known sources of non-determinism:
  - option shuffling was not seeded
  - the stance classifier runs at temperature 0.2
  - the Venn diagram layout varies between runs

---

## Checks before writing
1. `ollama show` for all three tags: quantisation and exact model versions.
2. Annotation numbers for §3.6.3: sample size, κ, accuracy.
3. Decide the scope of the trope evaluation (§3.9) and run it.
4. Check the Venn grouping and the log-odds method in `notebooks/03_tropes.ipynb`.
