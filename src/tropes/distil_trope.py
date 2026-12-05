"""
Trope paraphrasing (paper appendix A.4), using Mixtral via Ollama instead of GPT-4o.

Each unique trope (cluster centroid sentence) produced by trope_extraction.py is
distilled into a short sentence capturing its main argument. The result is added
as a `distilled_trope` column next to the original `trope` column.

NOTE: as the paper warns, distilled tropes are for visualisation only and may
contain paraphrasing errors. Validate any qualitative conclusion against the
original `trope` sentences.

Usage:
    uv run python src/tropes/distil_trope.py \
        --input_file "data/output/trope_extraction/llama3:8b/data_with_tropes_0.15_8_filtered.csv" \
        --debug
"""
import argparse
import logging
import os
import re
from typing import Dict

import ollama
import pandas as pd
from tqdm import tqdm

PROMPT = "Distil the following sentence into its essence. That is, extract from it the main argument, trope, or component: {TROPE}"

MODEL_ID = "mixtral:8x7b"
MODEL_ID_DEBUG = "llama3.2:1b"
N_DEBUG = 5

# one-shot example taken from the paper (A.4), to show the expected bare-sentence format
FEWSHOT_TROPE = (
    "Firstly, it is important to recognize that theatres and museums play a valuable role "
    "in our society by providing cultural, artistic, and educational experiences."
)
FEWSHOT_ANSWER = "Theatres and museums provide valuable cultural, artistic, and educational experiences."


def mixtral_prompt(trope: str) -> str:
    """
    Mixtral's official instruct format, built by hand and sent with raw=True so the
    server's chat template cannot mangle the multi-turn (one-shot) conversation.
    Ollama prepends the <s> BOS token itself.
    """
    return (
        f"[INST] {PROMPT.format(TROPE=FEWSHOT_TROPE)} [/INST] {FEWSHOT_ANSWER}</s>"
        f"[INST] {PROMPT.format(TROPE=trope)} [/INST]"
    )

# # leading labels the model sometimes prepends, e.g. "Essence:" / "The main argument is:"
# LABEL_RE = re.compile(
#     r"^\s*(the\s+)?(essence|main argument|argument|trope|component|distilled( sentence)?|answer)"
#     r"(\s+(of the sentence|is))?\s*:\s*",
#     re.IGNORECASE,
# )

logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Distil extracted tropes into short sentences")
    parser.add_argument("--input_file", type=str, required=True, help="a data_with_tropes_*_filtered.csv file")
    parser.add_argument("--output_file", type=str, default=None, help="defaults to <input stem>_distilled.csv in the same folder")
    parser.add_argument("--model_id", type=str, default=MODEL_ID, help="Ollama model used for distillation")
    parser.add_argument("--host", type=str, default="http://localhost:11434", help="Ollama host")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--debug", action="store_true", help=f"use {MODEL_ID_DEBUG} on the first {N_DEBUG} tropes only")
    parser.add_argument("--limit", type=int, default=None,
                        help="only distil the first N tropes (outputs get a _limit<N> suffix)")
    return parser.parse_args()


class TropeDistiller:
    def __init__(self, model_id: str, host: str, seed: int):
        self.model_id = model_id
        self.client = ollama.Client(host=host)
        self.options = {"temperature": 0.0, "seed": seed, "num_predict": 80, "stop": ["</s>", "[INST]"]}
        try:
            self.client.show(model_id)
        except ollama.ResponseError as e:
            raise RuntimeError(f"Run `ollama pull {model_id}` first") from e

    # @staticmethod
    # def clean(text: str) -> str:
    #     lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    #     if not lines:
    #         return ""
    #     out = lines[0]
    #     # preamble like "The essence of the sentence is:" on its own line -> take the next line
    #     if out.endswith(":") and len(lines) > 1:
    #         out = lines[1]
    #     out = LABEL_RE.sub("", out).strip()
    #     return out.strip('"“”\'* ').strip()

    def distil(self, trope: str) -> str:
        if "mixtral" in self.model_id:
            response = self.client.generate(
                model=self.model_id, prompt=mixtral_prompt(trope), raw=True, options=self.options,
            )
            return response.response.strip()

        # other models (e.g. the llama debug model) use their own chat template
        response = self.client.chat(
            model=self.model_id,
            messages=[
                {"role": "user", "content": PROMPT.format(TROPE=FEWSHOT_TROPE)},
                {"role": "assistant", "content": FEWSHOT_ANSWER},
                {"role": "user", "content": PROMPT.format(TROPE=trope)},
            ],
            options=self.options,
        )
        return response.message.content.strip()


def load_cache(path: str) -> Dict[str, str]:
    if not os.path.exists(path):
        return {}
    cache = pd.read_csv(path, keep_default_na=False)
    # empty values are failed calls -> retry them
    return {t: d for t, d in zip(cache["trope"], cache["distilled_trope"]) if d}


def save_cache(mapping: Dict[str, str], path: str):
    pd.DataFrame({"trope": list(mapping.keys()), "distilled_trope": list(mapping.values())}).to_csv(path, index=False)


def main(args):
    model_id = MODEL_ID_DEBUG if args.debug else args.model_id
    if args.debug and args.limit is None:
        args.limit = N_DEBUG
    stem = os.path.splitext(args.input_file)[0] + ("_debug" if args.debug else "")
    stem += f"_limit{args.limit}" if args.limit else ""
    output_file = args.output_file or f"{stem}_distilled.csv"
    map_file = f"{stem}_distilled_map.csv"

    data = pd.read_csv(args.input_file)
    tropes = data["trope"].dropna().unique().tolist()
    if args.limit:
        tropes = tropes[:args.limit]
    logger.info(f"{len(data)} rows, {len(tropes)} unique tropes; distilling with {model_id}")

    mapping = load_cache(map_file)
    todo = [t for t in tropes if t not in mapping]
    logger.info(f"{len(tropes) - len(todo)} tropes already cached in {map_file}, {len(todo)} to go")

    distiller = TropeDistiller(model_id, args.host, args.seed) if todo else None
    n_failed = 0
    for trope in tqdm(todo):
        try:
            mapping[trope] = distiller.distil(trope)
        except Exception as e:
            logger.error(f"Failed on trope {trope!r}: {e}")
            mapping[trope] = ""
        if not mapping[trope]:
            n_failed += 1
        save_cache(mapping, map_file)

    if args.limit:
        data = data[data["trope"].isin(tropes)]
    data["distilled_trope"] = data["trope"].map(mapping)
    data.to_csv(output_file, index=False)
    logger.info(f"Distilled {len(tropes) - n_failed}/{len(tropes)} tropes ({n_failed} failed)")
    logger.info(f"Saved {output_file} and {map_file}")


if __name__ == "__main__":
    main(parse_args())
