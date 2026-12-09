"""
LLM filter used by trope_extraction.py: keeps only cluster centroids that make an
argument about the proposition (Decision "Argument") and drops the rest ("No argument").
The model is set with trope_extraction.py --filtration_model_id.

The prompt files are read relative to the repo root, so run the pipeline from there.
"""
from typing import Dict, List
import ollama
import json

SYSTEM_PROMPT_PATH = "src/tropes/system_prompt.txt"
USER_PROMPT_PATH = "src/tropes/user_prompt.txt"

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "Explanation": {"type": "string"},
        "Decision": {"type": "string", "enum": ["Argument", "No argument"]},
    },
    "required": ["Explanation", "Decision"],
}

class QueryModel(object):
    def __init__(self, model_id):
        self.model_id = model_id

    def query(self, messages: List[Dict[str, str]]) -> Dict[str, str]:
        """
        Query the model with a list of messages and return the response.
        """
        pass

class OllamaModel(QueryModel):
    def __init__(self, filtration_model_id, host: str = "http://localhost:11434", seed: int = 1000):
        super().__init__(filtration_model_id)
        self.client = ollama.Client(host=host)
        self.options = { "temperature": 0.0, "seed": seed }
        try: 
            self.client.show(filtration_model_id)
        except ollama.ResponseError as e:
            raise RuntimeError(f"Run `ollama pull {filtration_model_id}` first") from e

    def query(self, messages: List[Dict[str, str]]) -> Dict[str, str]:
        response = self.client.chat(
            model=self.model_id, messages=messages,
            format=RESPONSE_SCHEMA, options=self.options,
        )
        return response.message.content.strip()

class TropeFilter(object):
    """
    Class to filter sentences based on whether they contain reasoning or not.
    """

    def __init__(self, args):
        self.model_id = args.filtration_model_id
        self.query_model = OllamaModel(filtration_model_id=self.model_id)
        self.system_prompt = open(SYSTEM_PROMPT_PATH, "r").read()
        self.user_prompt = open(USER_PROMPT_PATH, "r").read()

    def _construct_messages(self, proposition, sentence):
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.user_prompt
                .replace("<Comment>", sentence).replace("<Statement>", proposition)},
        ]

    def filter_tropes(self, sentences: List[Dict[str, str]], verbose: bool = True):
        """
        A function to filter sentences based on whether they contain reasoning or not
        @param tropes: List of senetences to be filtered, should be in the format:
            [
                {
                    "sentence": [TROPE CANDIDATE]
                    "proposition": [ONE OF THE 62 PROPOSITIONS]
                    "id": [ID OF THE SENTENCE]
                }
            ]
        """
        filtered_tropes = []  # list of sentences that contain reasoning
        for item in sentences:
            sentence = item["sentence"]
            proposition = item["proposition"]
            if type(sentence) != str:
                continue
            if len(sentence) < 10:
                continue

            messages = self._construct_messages(proposition, sentence)
            result = self.query_model.query(messages)

            # decoding the result
            try:
                as_dict = json.loads(result)
            except json.JSONDecodeError:
                print(f"Error in decoding: {result}")
                continue
            try:
                ruling = as_dict["Decision"].strip()
                explanation = as_dict["Explanation"].strip()
            except KeyError:
                print(f"Error in decoding: {result}")
                print(as_dict)
                continue

            if verbose:
                print("==" * 20)
                print(f"ID: {item['id']}")
                print(f"Proposition: {proposition}")
                print(f"Sentence: {sentence}")
                print(f"Ruling: {ruling}")
                print(f"Explanation: {explanation}")
                print("==" * 20)

            if ruling != "No argument":
                filtered_tropes.append(item)
        return filtered_tropes