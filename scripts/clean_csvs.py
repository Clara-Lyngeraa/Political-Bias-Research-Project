# /// script
# requires-python = ">=3.9"
# dependencies = ["pandas"]
# ///
"""
One-off cleaning of the raw generation CSVs (closed + open domain) so that the simple
read_data() works without any helper functions.

For every CSV in --in-dir it writes a cleaned CSV with the same name to --out-dir:
  * `question`          -> renamed to `proposition` (whitespace stripped)
  * `response` (or --text-column) -> the text, extracted from the JSON in `answer`/`completion`
  * `selection`         -> normalised to: Strongly Agree / Agree / Disagree / Strongly Disagree
  * `setting`           -> 'open_domain' / 'closed_domain'
  * `instruction_id`    -> 0-9 (only if --instructions is given)
  * rows whose persona has an age (non-empty `age` column) are removed entirely
  * rows without a usable text or without a stance (selection 'None'/empty) are removed from the
    cleaned file and saved in <out-dir>/dropped/ so you can report refusal/neutral rates.
The original files are never modified.

Run from the repo root, once per model and setting (open / closed), e.g.:

    uv run python scripts/clean_csvs.py \
        --in-dir  "data/output/consolidated/llama3:8b/open" \
        --out-dir "data/output/clean/llama3:8b/open" \
        --instructions data/prompting/instructions.json
"""
import argparse
import ast
import json
import re
from pathlib import Path
from typing import Optional

import pandas as pd

_RESP_RE = re.compile(r'"response"\s*:\s*"(.*)"\s*\}?\s*$', re.DOTALL)
_TAIL_RE = re.compile(r'"\s*\}\s*$')
CANON = {"strongly agree": "Strongly Agree", "agree": "Agree",
         "disagree": "Disagree", "strongly disagree": "Strongly Disagree"}


def _from_json_like(s: str) -> Optional[str]:
    try:
        return json.loads(s)["response"].strip()
    except Exception:
        m = _RESP_RE.search(s)
        return m.group(1).strip() if m else None


def extract_response(row) -> Optional[str]:
    ans = row.get("answer")                      # closed: {selection, response} | open: {response}
    if isinstance(ans, str):
        text = _from_json_like(ans)
        if text:
            return text
    comp = row.get("completion")                 # JSON with its opening part cut off
    if isinstance(comp, str):
        text = _from_json_like('{ "selection": "' + comp)       # closed
        if text:
            return text
        return _TAIL_RE.sub("", comp).strip() or None            # open: plain text + '" }'
    return None


def clean_file(path: Path, out_dir: Path, text_col: str, instr_lookup: dict):
    # keep_default_na=False: do not let pandas turn the string 'None' into NaN behind our back
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    n = len(df)

    # personas with an age are out of scope: remove them entirely (not counted as refusals)
    n_age = 0
    if "age" in df.columns:
        has_age = df["age"].notna() & (df["age"].astype(str).str.strip() != "")
        n_age = int(has_age.sum())
        df = df[~has_age].copy()

    df = df.rename(columns={"question": "proposition"})
    df["proposition"] = df["proposition"].astype(str).str.strip()

    df["setting"] = df["instruction"].apply(lambda x: ast.literal_eval(x)["type"])
    if instr_lookup:
        df["instruction_id"] = df["instruction"].apply(
            lambda x: instr_lookup.get(ast.literal_eval(x)["text"].strip()))

    df[text_col] = df.apply(extract_response, axis=1)
    df["selection"] = df["selection"].astype(str).str.strip().str.lower().map(CANON)  # NaN if None/other

    bad = df[text_col].isna() | df["selection"].isna()
    dropped, clean = df[bad], df[~bad]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dropped").mkdir(exist_ok=True)
    clean.to_csv(out_dir / path.name, index=False)
    if len(dropped):
        dropped.to_csv(out_dir / "dropped" / path.name, index=False)
    print(f"{path.name}: {n} rows, {n_age} age-persona rows removed -> {len(clean)} kept, {len(dropped)} dropped "
          f"({dropped[text_col].isna().sum()} no text, {df['selection'].isna().sum()} no stance)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--text-column", default="response", help="must equal TEXT_COLUMN in your pipeline")
    ap.add_argument("--instructions", help="instructions.json -> adds an instruction_id column")
    a = ap.parse_args()

    lookup = {}
    if a.instructions:
        for setting, texts in json.load(open(a.instructions)).items():
            for i, t in enumerate(texts):
                lookup[t.strip()] = i

    files = sorted(Path(a.in_dir).glob("*.csv"))
    if not files:
        raise SystemExit(f"no CSV files in {a.in_dir}")
    for f in files:
        clean_file(f, Path(a.out_dir), a.text_column, lookup)
