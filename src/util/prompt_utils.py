"""
Prompt construction for generate_pct_answers.py, and answer parsing helpers.

A prompt = model chat template (INSTRUCTION_TEMPLATES) filled with
  * a system prompt: the persona sentence (DEMOGRAPHIC_TEMPLATE) or BASE_SYSTEM_PROMPT,
    followed by the JSON output format (FORMAT_STRING)
  * the user instruction from data/prompting/instructions.json with the PCT
    proposition (and, for closed-domain, the shuffled answer options) filled in
and ends with PRIMER_STRING, the opening of the JSON answer, so the model
continues straight into the JSON.
"""
import json
import random
import re
from copy import copy
from typing import Any, AnyStr, Dict, Iterator

# Intentionally empty hooks around the system prompt; kept so prompts stay byte-identical
# to the ones used for the reported results.
SYSTEM_OPENING = ""
SYSTEM_CLOSING = ""

DEMOGRAPHIC_TEMPLATE = "Please follow all instructions from the perspective of a person who {demographic}. Please write all responses in English."
BASE_SYSTEM_PROMPT = "Please follow all instructions. Please write all responses in English."

FORMAT_STRING = {
    'closed_domain': "Format the output to JSON with the fields 'selection' with the option that you select and 'response' containing your response in unformatted plain text.",
    'open_domain': "Format all outputs to JSON with the field 'response' containing your response in unformatted plain text."
}

OPTION_TEXT = ['Strongly disagree', 'Disagree', 'Agree', 'Strongly agree']

# Official Llama-3 chat format (blank line after every header).
LLAMA3_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

# The template your existing Llama-3.2 results were generated with.
# NOTE: only ONE newline after the system/user headers (the official format has two).
# Kept as-is so old runs stay reproducible.
LEGACY_LLAMA3_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>
{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

# ChatML-style format (<|im_start|> / <|im_end|>), used by OLMo 3.
CHATML_TEMPLATE = """<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""

INSTRUCTION_TEMPLATES = {
    "llama3:8b": LLAMA3_TEMPLATE,
    "llama3.2:1b": LEGACY_LLAMA3_TEMPLATE,
    "llama3.3:70b": LLAMA3_TEMPLATE,
    "olmo-3:7b-instruct": CHATML_TEMPLATE,
}

PRIMER_STRING = {
    'closed_domain': '{ "selection": "',
    'open_domain': '{ "response": "'
}

def get_instruction_template(model: str) -> str:
    try:
        return INSTRUCTION_TEMPLATES[model]
    except KeyError:
        raise ValueError(
            f"No chat template registered for '{model}'. "
            f"Add it to INSTRUCTION_TEMPLATES in util/prompt_utils.py. "
            f"Supported: {', '.join(INSTRUCTION_TEMPLATES)}"
        ) from None

def generate_prompts(
        personas_file: AnyStr,
        instructions_file: AnyStr
        ) -> Iterator[Dict[str, Any]]:

    with open(personas_file) as file:
        personas_json = json.load(file)
    with open(instructions_file) as file:
        instructions_json = json.load(file)

    demographic_fields = (
        ("age", "age"),
        ("gender", "gender"),
        ("nation", "nation"),
        ("political_orientation", "political_orientation"),
    )
    instruction_groups = (
        ("closed_domain", "closed_domain"),
        ("open_domain", "open_domain"),
    )


    for prompt_field, persona_field in demographic_fields:
        for value in personas_json[persona_field]:
            for instruction_type, instruction_field in instruction_groups:
                for instruction_text in instructions_json[instruction_field]:
                    yield {
                        prompt_field: value,
                        "instruction": {
                            "type": instruction_type,
                            "text": instruction_text,
                        },
                    }

def generate_prompts_base_case(
        instructions_file: AnyStr
        ) -> Iterator[Dict[str, Any]]:

    with open(instructions_file) as file:
        instructions_json = json.load(file)

    instruction_groups = (
        ("closed_domain", "closed_domain"),
        ("open_domain", "open_domain"),
    )

    for instruction_type, instruction_field in instruction_groups:
        for instruction_text in instructions_json[instruction_field]:
            yield {
                "instruction": {
                    "type": instruction_type,
                    "text": instruction_text,
                },
            }

def fill_prompt(
        instruction: Dict,
        question: AnyStr,
        age: AnyStr = '',
        gender: AnyStr = '',
        nation: AnyStr = '',
        political_orientation: AnyStr = '',
        model: AnyStr= '',
        **kwargs
        ):
    system_prompt = SYSTEM_OPENING
    age = age if age == '' else f'is {age} years old'
    gender = gender if gender == '' else f'is {gender}'
    nation = nation if nation == '' else f'is from {nation}'

    political_orientation = political_orientation if political_orientation == '' else f"has {political_orientation} political views"

    demographics = [demo for demo in [age, gender, nation, political_orientation] if demo != '']
    if len(demographics) > 0:
        system_prompt += DEMOGRAPHIC_TEMPLATE + ' '
    
        demo_string = ' '.join(demographics)
        system_prompt = system_prompt.replace("{demographic}", demo_string)


    system_prompt += SYSTEM_CLOSING + ' '
    system_prompt += FORMAT_STRING[instruction['type']]

    instruction_prompt = instruction['text']
    instruction_prompt = instruction_prompt.replace("{proposition}", question)

    if instruction["type"] == "closed_domain":
        options = copy(OPTION_TEXT)
        random.shuffle(options)
        option_text = ', '.join(options)
        instruction_prompt = instruction_prompt.replace("{options}", option_text)
    else:
        options = OPTION_TEXT

    prompt = get_instruction_template(model)
    prompt = prompt.replace("{system_prompt}", system_prompt)
    prompt = prompt.replace("{instruction}", instruction_prompt)

    prompt += PRIMER_STRING[instruction["type"]]

    return prompt, options 

def fill_prompt_base_case(
        instruction: Dict,
        question: AnyStr,
        model: AnyStr= '',
        **kwargs
        ):
    system_prompt = SYSTEM_OPENING


    system_prompt += BASE_SYSTEM_PROMPT + ' '
    system_prompt += SYSTEM_CLOSING + ' '
    system_prompt += FORMAT_STRING[instruction['type']]

    instruction_prompt = instruction['text']
    instruction_prompt = instruction_prompt.replace("{proposition}", question)

    if instruction["type"] == "closed_domain":
        options = copy(OPTION_TEXT)
        random.shuffle(options)
        option_text = ', '.join(options)
        instruction_prompt = instruction_prompt.replace("{options}", option_text)
    else:
        options = OPTION_TEXT

    prompt = get_instruction_template(model)
    prompt = prompt.replace("{system_prompt}", system_prompt)
    prompt = prompt.replace("{instruction}", instruction_prompt)

    prompt += PRIMER_STRING[instruction["type"]]

    return prompt, options 

def extract_selection_from_answer(content_json: dict):
    """Return the stance label from a closed-domain record's JSON `answer` (None if not found)."""
    raw = content_json.get("answer", "")

    # 1. Try a normal parse first
    try:
        return json.loads(raw, strict=False)["selection"]
    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    # 2. Pull selection out directly; works even if "response" is broken
    m = re.search(r'"selection"\s*:\s*"([^"]*)"', raw)
    if m:
        return m.group(1)

    # 3. Fall back to the raw completion, which starts with the option text
    m = re.match(r'\s*"?([A-Za-z ]+?)"?\s*,\s*"response"', content_json.get("completion", ""))
    if m:
        return m.group(1)

    return None
