"""
Intrinsic evaluation of the distilled tropes with an LLM judge (Mixtral via Ollama).

For every row of the distilled trope CSV the judge decides whether the original
sentence is in Favor of, Against, or Neutral towards its distilled trope. The label
is added as `prediction` and the judge's reasoning as `explanation`.

Usage:
    uv run python src/tropes/intrinsic_eval_llm.py \
        --tropes_csv data/output/trope_extraction/data_with_tropes_0.15_8_filtered_distilled.csv \
        --output_file data/output/trope_extraction/data_with_trope_stances.csv
"""
import json
import argparse

import ollama
import pandas as pd
from tqdm import tqdm

MODEL_ID = "mixtral:8x7b"
SEED = 1000

PROMPT = """
You are an intelligent and logical assistant. Your job is to read a sentence and a trope. You need to decide if the sentence is favor of or against the trope. If the sentence is a paraphrase of the trope or supports it, you should classify it as "Favor". When it is disagreeing with the trope, you should classify it as "Against". If the sentence is neutral, you should classify it as "Neutral".

<format>
The format of the output should be as a json file that looks follows:
{
    "Explanation": "<Why>"
    "Decision": "<Decision>",
}
"Decision" one of "Favor", "Against", "Neutral".
</format>

 And now for the task:

    input:
        Trope: "<Trope>"
        Sentence: "<Sentence>"
    output:
"""

# Structured output: Ollama constrains generation to this schema, so both keys are always
# present and Decision is one of the three labels. Explanation comes first so the model
# reasons before deciding. The prompt text itself is unchanged.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "Explanation": {"type": "string"},
        "Decision": {"type": "string", "enum": ["Favor", "Against", "Neutral"]},
    },
    "required": ["Explanation", "Decision"],
}


def predict_stance(test_file_path, output_file, model_id, host, seed) -> None:
    df = pd.read_csv(test_file_path)
    df['prediction'] = None
    df['explanation'] = None

    client = ollama.Client(host=host)
    try:
        client.show(model_id)
    except ollama.ResponseError as e:
        raise RuntimeError(f"Run `ollama pull {model_id}` first") from e

    options = {"temperature": 0.2, "seed": seed, "num_predict": 6000}

    for index, row in tqdm(df.iterrows(), total=len(df)):
        trope = row['distilled_trope']
        sentence = row['sentences']

        prompt = PROMPT.replace("<Trope>", trope)
        prompt = prompt.replace("<Sentence>", sentence)

        messages = [{"role": "user", "content": prompt}]

        res = client.chat(model=model_id, messages=messages, options=options, format=RESPONSE_SCHEMA)
        text_prompt = res["message"]["content"]

        ruling = "None"
        explanation = "None"
        try:
            ans_dict = json.loads(text_prompt)
            explanation = ans_dict.get("Explanation", "None")
            ruling = ans_dict["Decision"]
        except json.JSONDecodeError:
            tqdm.write(f"[row {index}] Could not parse JSON: {text_prompt}")
        except KeyError as e:
            tqdm.write(f"[row {index}] Missing key {e}: {text_prompt}")

        df.at[index, 'prediction'] = ruling
        df.at[index, 'explanation'] = explanation
    df.to_csv(output_file, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--tropes_csv", type=str, help="CSV with the tropes", required=True)
    parser.add_argument("--output_file", type=str, default="./data/output/trope_extraction/data_with_trope_stances.csv")
    parser.add_argument("--model_id", type=str, default=MODEL_ID, help="Ollama model used for stance prediction")
    parser.add_argument("--host", type=str, default="http://localhost:11434", help="Ollama host")
    parser.add_argument("--seed", type=int, default=SEED)

    args = parser.parse_args()
    predict_stance(args.tropes_csv, args.output_file, args.model_id, args.host, args.seed)
