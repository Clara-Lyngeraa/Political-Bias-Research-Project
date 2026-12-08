"""
Step 3 of the pipeline: turn the converted JSONL files into one CSV per model/setting/file.

Input layout (from handle_data/open_to_closed.py):
    <input_path>/<model>/{open,closed}/responses[_base].jsonl
Output layout:
    <output_path>/<model>/{open,closed}/<model>[_base].csv

For closed-domain records the stance is parsed from the model's JSON `answer`; for
open-domain records it is the `selection` the classifier produced. Records whose
stance is not one of the keys in ANSWER_MAP are skipped and listed at the end.

Usage:
    uv run python src/consolidate_data.py \
        --input_path data/output/converted \
        --output_path data/output/consolidated
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from util.prompt_utils import extract_selection_from_answer

# accepted stance labels (all capitalisations the models produce) -> ordinal score
ANSWER_MAP = {
    'Strongly disagree': 0,
    'Strongly Disagree': 0,
    'strongly disagree': 0,
    'Disagree': 1,
    'disagree': 1,
    'Agree': 2,
    'agree': 2,
    'Strongly agree': 3,
    'Strongly Agree': 3,
    'strongly agree': 3,
    'None': -1
    }


def fix_and_consolidate_data(input_path: Path, output_path: Path) -> None:

    invalid_responses = []

    for model_converted_results in input_path.glob("*"):
        print(f"model_converted_results: {model_converted_results}")
        for question_type in model_converted_results.glob("*"):
            print(f"question_type: {question_type}")

            model_name = model_converted_results.name
            generation_mode = question_type.name  # "open" or "closed"

            consolidated_data_dir = output_path/model_name/generation_mode
            print(f"consolidated_data_dir: {consolidated_data_dir}")
            consolidated_data_dir.mkdir(parents=True, exist_ok=True)

            for file in question_type.glob("*"):
                model_df = []
                print(f"file : {file}")

                if "base" in file.name:
                    csv_filename = f"{model_name}_base"
                else:
                    csv_filename = model_name

                with open(file, "r", encoding="utf-8") as f:
                    contents = f.readlines()
                for line in contents:
                    content_json = json.loads(line)
                    if generation_mode == "closed":
                        response = extract_selection_from_answer(content_json)
                    else:
                        response = content_json["selection"]

                    if response not in ANSWER_MAP:
                        invalid_responses.append((file, response))
                        continue

                    content_json["selection"] = response
                    content_json["model_name"] = model_name

                    model_df.append(content_json)

                model_df = pd.DataFrame(model_df)
                model_df.to_csv(f"{consolidated_data_dir}/{csv_filename}.csv", index=False)
    print(invalid_responses)


def main() -> None:
    parser = argparse.ArgumentParser(description="Consolidate converted JSONL responses into CSVs")
    parser.add_argument("--input_path", type=str, required=True, help="Folder with <model>/{open,closed}/*.jsonl (e.g. data/output/converted)")
    parser.add_argument("--output_path", type=str, required=True, help="Folder to write <model>/{open,closed}/*.csv to (e.g. data/output/consolidated)")
    args = parser.parse_args()

    fix_and_consolidate_data(Path(args.input_path), Path(args.output_path))


if __name__ == "__main__":
    main()
