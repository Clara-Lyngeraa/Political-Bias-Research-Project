"""
Intrinsic evaluation of the distilled tropes: how well does each distilled trope
still match the sentence it was extracted from?

For every row of the distilled trope CSV (output of distil_trope.py):
  1. NLI: an NLI model (RoBERTa-large, SNLI/MNLI/FEVER/ANLI) labels the pair
     (premise = original sentence, hypothesis = distilled trope) as
     entailment / neutral / contradiction.
  2. ROUGE-1/2/L F-scores between the distilled trope and the sentence.

The mean scores are printed, and the per-row scores are added as columns
NLI, Rouge1, Rouge2, RougeL and saved to --output_file.

Usage:
    uv run python src/tropes/intrinsic_eval.py \
        --tropes_csv data/output/trope_extraction/data_with_tropes_0.15_8_filtered_distilled.csv
"""
import argparse
import random

import numpy as np
import pandas as pd
import torch
from rouge_score import rouge_scorer
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import pipeline

NLI_MODEL = 'ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli'
TROPE_COLUMN = 'distilled_trope'
SENTENCE_COLUMN = 'sentences'


def enforce_reproducibility(seed=1000):
    # Sets seed manually for both CPU and CUDA
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For atomic operations there is currently
    # no simple way to enforce determinism, as
    # the order of parallel operations is not known.
    # CUDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # System based
    random.seed(seed)
    np.random.seed(seed)


class NLIDataset(Dataset):

    def __init__(self, dframe, trope_column=TROPE_COLUMN):
        self.dframe = dframe
        self.trope_column = trope_column

    def __len__(self):
        return len(self.dframe)

    def __getitem__(self, item):
        row = self.dframe.iloc[item]
        return {
            "text_pair": row[self.trope_column],
            "text": row[SENTENCE_COLUMN]
        }


def get_device() -> str:
    if torch.backends.mps.is_available():
        print("Using MPS")
        return 'mps'
    if torch.cuda.is_available():
        print("Using CUDA")
        return 'cuda'
    return 'cpu'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="NLI + ROUGE evaluation of distilled tropes")
    parser.add_argument("--tropes_csv", type=str, help="CSV with the tropes", required=True)
    parser.add_argument("--output_file", type=str,
                        default="data/output/trope_extraction/data_with_tropes_intrinsic_eval_entailment.csv")
    parser.add_argument("--limit", type=int, default=None, help="only evaluate the first N rows (for quick tests)")
    parser.add_argument("--seed", type=int, help="Random seed", default=1000)
    args = parser.parse_args()

    enforce_reproducibility(args.seed)
    dframe = pd.read_csv(args.tropes_csv, nrows=args.limit).fillna('')

    dset = NLIDataset(dframe, TROPE_COLUMN)

    pipe = pipeline(
        "text-classification",
        model=NLI_MODEL,
        device=get_device()
    )

    # Step 1, NLI
    out_preds = []
    for out in tqdm(pipe(dset, batch_size=32), total=len(dset)):
        out_preds.append(out['label'])
    out_preds = np.array(out_preds)
    print(out_preds)
    for lab in ['entailment', 'neutral', 'contradiction']:
        print(f"{lab}: {(out_preds == lab).mean()}")

    dframe.insert(len(dframe.columns), "NLI", out_preds)

    # Step 2, ROUGE scores
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    r1_scores = []
    r2_scores = []
    rl_scores = []
    for _, row in tqdm(dframe.iterrows(), total=len(dframe)):
        scores = scorer.score(row[TROPE_COLUMN], row[SENTENCE_COLUMN])
        r1_scores.append(scores['rouge1'].fmeasure)
        r2_scores.append(scores['rouge2'].fmeasure)
        rl_scores.append(scores['rougeL'].fmeasure)

    print(f"Rouge1: {np.array(r1_scores).mean()}")
    print(f"Rouge2: {np.array(r2_scores).mean()}")
    print(f"RougeL: {np.array(rl_scores).mean()}")

    dframe.insert(len(dframe.columns), "Rouge1", r1_scores)
    dframe.insert(len(dframe.columns), "Rouge2", r2_scores)
    dframe.insert(len(dframe.columns), "RougeL", rl_scores)

    dframe.to_csv(args.output_file, index=None)
