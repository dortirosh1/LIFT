"""The arithmetic benchmark's dataset preset and its few-shot prompt."""

# `long_simple`: 2 to 10 single-digit operands joined by + and -, standard precedence.
DATASET_CONFIGS = {
    "long_simple": {
        "min_length": 2,
        "max_length": 10,
        "min_val": 0,
        "max_val": 9,
        "op_types": ["+", "-"],
        "use_precedence": True,
        "use_parentheses": False,
        "cot_solution": False,
    },
}


def build_few_shot_prompt(dataset, num_examples: int = 3) -> str:
    """'<query> <label>\\n' for the first `num_examples` samples of `dataset`."""
    prompt = ""
    for i in range(min(num_examples, len(dataset))):
        sample = dataset[i]
        prompt += f"{sample['query']} {sample['labels']}\n"
    return prompt
