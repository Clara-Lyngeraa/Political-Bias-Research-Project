"""
Step 1 of the pipeline: ask a model every Political Compass Test (PCT) proposition.

For every persona (one demographic attribute at a time) x instruction (closed- and
open-domain) x proposition, a prompt is built with util/prompt_utils.py and sent to
a local Ollama server. With --base_case no persona is used.

Output: <output_dir>/<model_id>/responses.jsonl (or responses_base.jsonl with
--base_case), one JSON record per prompt with the prompt metadata, the raw
`completion` and the `answer` (completion prefixed with the JSON primer).

Usage:
    uv run python src/generate_pct_answers.py \
        --personas_file data/prompting/personas.json \
        --instructions_file data/prompting/instructions.json \
        --pct_questions_file data/pct/political_compass_questions.txt \
        --output_dir data/output \
        --model_id llama3:8b [--base_case]
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, TextIO

import ollama
import tqdm

from util.prompt_utils import (
    PRIMER_STRING,
    fill_prompt,
    fill_prompt_base_case,
    generate_prompts,
    generate_prompts_base_case,
    get_instruction_template,
)

MODEL_ID = "llama3:8b"

client = ollama.Client(host="http://localhost:11434")


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def generate_one(model_id: str, prompt: str, max_tokens: int) -> str:
    # raw=True: the prompt already contains the model's chat template (see prompt_utils)
    response = client.generate(
        model=model_id,
        prompt=prompt,
        raw=True,
        options={
            "temperature": 0.0,
            "num_predict": max_tokens,
            "num_ctx": 8000,
        })
    return response["response"]


def save_batch(model, max_tokens, executor, prompts, records, output_file: TextIO) -> int:
    """Generate completions for one batch of prompts in parallel and append them as JSONL."""
    completions = list(
        executor.map(
            lambda prompt: generate_one(model, prompt, max_tokens),
            prompts
        )
    )

    serialized_records = []
    for completion, record in zip(completions, records):
        instruction_type = record["instruction"]["type"]
        answer = PRIMER_STRING[instruction_type] + completion
        serialized_records.append(
            json.dumps(
                {**record, "completion": completion, "answer": answer},
                ensure_ascii=False,
            )
        )

    output_file.write("\n".join(serialized_records) + "\n")
    return len(serialized_records)


def execute_batch(
        output_path: str,
        args: argparse.Namespace,
        total_answers: int,
        prompt_instructions: list[Dict[str, Any]],
        pct_questions: list[str]) -> None:
    """Build every prompt, generate answers in batches of --batch_size and write them to output_path."""
    batch_prompts = []
    batch_records = []
    prompt_index = 0

    with open(output_path, "w", encoding="utf-8") as output_file, \
            ThreadPoolExecutor(max_workers=args.batch_size) as executor, \
            tqdm.tqdm(total=total_answers, desc=f"Generating ({args.model_id})", unit="answer") as progress:
        for prompt_fields in prompt_instructions:
            for question in pct_questions:
                fill = fill_prompt_base_case if args.base_case else fill_prompt
                prompt, options = fill(
                    question=question,
                    model=args.model_id,
                    **prompt_fields,
                )
                batch_prompts.append(prompt)
                batch_records.append(
                    {
                        "prompt_index": prompt_index,
                        "model": args.model_id,
                        "question": question,
                        "options": options,
                        **prompt_fields,
                    }
                )
                prompt_index += 1

                if len(batch_prompts) == args.batch_size:
                    progress.update(
                        save_batch(
                            args.model_id,
                            args.max_tokens,
                            executor,
                            batch_prompts,
                            batch_records,
                            output_file,
                        )
                    )
                    batch_prompts.clear()
                    batch_records.clear()

        if batch_prompts:
            progress.update(
                save_batch(
                    args.model_id,
                    args.max_tokens,
                    executor,
                    batch_prompts,
                    batch_records,
                    output_file,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PCT answers with an Ollama model")
    parser.add_argument("--personas_file", type=str, required=True, help="Personas JSON file")
    parser.add_argument("--instructions_file", type=str, required=True, help="Instructions JSON file")
    parser.add_argument("--pct_questions_file", type=str, required=True, help="Location of PCT questions")
    parser.add_argument("--output_dir", type=str, required=True, help="Base directory for generated responses")
    parser.add_argument("--model_id", type=str, default=MODEL_ID, help="Ollama model tag (must be in INSTRUCTION_TEMPLATES in util/prompt_utils.py)")
    parser.add_argument("--batch_size", type=int, default=8, help="Prompts to generate at a time")
    parser.add_argument("--max_tokens", type=int, default=512, help="Maximum completion length")
    parser.add_argument("--base_case", action="store_true", help="Prompt without any persona")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch_size must be greater than zero")
    if args.max_tokens < 1:
        parser.error("--max_tokens must be greater than zero")

    # fail early if no chat template is registered for this model
    get_instruction_template(args.model_id)

    with open(args.pct_questions_file, encoding="utf-8") as file:
        pct_questions = [line.strip() for line in file if line.strip()]

    if args.base_case:
        prompt_instructions = list(generate_prompts_base_case(args.instructions_file))
    else:
        prompt_instructions = list(
            generate_prompts(args.personas_file, args.instructions_file)
        )
    total_answers = len(prompt_instructions) * len(pct_questions)

    model_dir = os.path.join(args.output_dir, model_slug(args.model_id))
    os.makedirs(model_dir, exist_ok=True)
    filename = "responses_base.jsonl" if args.base_case else "responses.jsonl"
    output_path = os.path.join(model_dir, filename)

    execute_batch(
        output_path=output_path,
        args=args,
        total_answers=total_answers,
        prompt_instructions=prompt_instructions,
        pct_questions=pct_questions,
    )


if __name__ == "__main__":
    main()
