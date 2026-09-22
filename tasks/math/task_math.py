from typing import Dict, Any
from task_base import Task
from math_answer import normalize_math_response
import json, random

class TaskMath(Task):
    def __init__(self):
        with open("prompts/math/math_full_prompt.txt", "r") as f:
            self.fully_specified_prompt = f.read()
        with open("prompts/math/math_system_prompt.txt", "r") as f:
            self.system_prompt = f.read()
        self.seed = 42
        random.seed(self.seed)

        self.answer_extraction_strategy = "gen"

    def get_dataset_file(self) -> str:
        return "data/evaluation/dataset.json"

    def get_samples(self, filter="full"):
        with open(self.get_dataset_file(), "r") as f:
            data = json.load(f)
        return [row for row in data if row["task"] == "math"]

    def get_task_name(self):
        return "math"
    
    def get_answer_description(self) -> str:
        return "The answer should be a single number (it could be decimal, or negative, or a fraction, etc.)."
    
    def generate_system_prompt(self, sample: Dict[str, Any]) -> str:
        return self.system_prompt

    def evaluator_function(self, extracted_answer: str, sample: Dict[str, Any]) -> bool:
        reference_text = f"{sample.get('question', '')}\n{sample['answer']}"
        predicted = normalize_math_response(
            extracted_answer, reference_text=reference_text
        )
        gold = normalize_math_response(sample["answer"], reference_text=reference_text)
        if predicted is None:
            return {
                "score": 0.0,
                "error": f"Answer could not be extracted: {extracted_answer!r}",
            }
        return {"score": float(gold is not None and predicted == gold)}

    def populate_fully_specific_prompt(self, sample: Dict[str, Any]) -> str:
        return self.fully_specified_prompt.replace("[[QUESTION]]", sample["question"])

    def populate_concat_prompt(self, sample: Dict[str, Any]) -> str:
        query = ""
        for shard in sample["shards"]:
            query += f"- {shard['shard']}\n"
        return self.fully_specified_prompt.replace("[[QUESTION]]", query)

    def extract_fully_specific_response(self, response: str, sample: Dict[str, Any]) -> str:
        # FIXME(hiro): "completion" is not the best name for the field because we ask for a full function
        return response["answer"]

    def process_original_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Process GSM8K sample for annotation UI display"""
        return {
            "task_id": sample["task_id"],
            "question": sample["question"],
            "answer": sample["answer"],
        }
