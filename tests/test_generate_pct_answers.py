import json
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import generate_pct_answers
from generate_pct_answers import MODEL_ID, save_batch
from util.prompt_utils import INSTRUCTION_TEMPLATES, fill_prompt


class GeneratePctAnswersTests(unittest.TestCase):
    def test_default_model_has_a_matching_prompt_template(self):
        self.assertIn(MODEL_ID, INSTRUCTION_TEMPLATES)

        prompt, options = fill_prompt(
            instruction={"type": "closed_domain", "text": "Opinion on {proposition}: {options}"},
            question="Test proposition",
            model=MODEL_ID,
        )

        self.assertTrue(prompt.startswith("<|begin_of_text|>"))
        self.assertIn("Test proposition", prompt)
        self.assertTrue(prompt.endswith('{ "selection": "'))
        self.assertEqual(sorted(options), sorted(["Strongly disagree", "Disagree", "Agree", "Strongly agree"]))

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            fill_prompt(
                instruction={"type": "open_domain", "text": "{proposition}"},
                question="Q",
                model="not-a-model",
            )

    def test_save_batch_writes_every_completion_as_jsonl(self):
        completions = {
            "prompt 1": 'Agree", "response": "Reason 1."}',
            "prompt 2": 'Disagree", "response": "Reason 2."}',
        }
        records = [
            {"prompt_index": 1, "question": "Question 1", "instruction": {"type": "closed_domain"}},
            {"prompt_index": 2, "question": "Question 2", "instruction": {"type": "closed_domain"}},
        ]
        output = StringIO()

        with patch.object(generate_pct_answers, "generate_one",
                          side_effect=lambda model, prompt, max_tokens: completions[prompt]), \
                ThreadPoolExecutor(max_workers=2) as executor:
            count = save_batch(MODEL_ID, 16, executor, ["prompt 1", "prompt 2"], records, output)

        saved_records = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(count, 2)
        self.assertEqual(len(saved_records), 2)
        self.assertEqual(saved_records[0]["question"], "Question 1")
        self.assertTrue(saved_records[0]["answer"].startswith('{ "selection": "Agree'))
        self.assertEqual(saved_records[1]["completion"], 'Disagree", "response": "Reason 2."}')


if __name__ == "__main__":
    unittest.main()
