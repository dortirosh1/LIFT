"""
Few-shot examples for two-hop evaluation.

These examples were selected based on testing - both the state vector model
and teacher model answer them correctly, so they won't encourage hallucination.

The examples are ordered by diversity - the first 5 cover 5 different relation types,
so you can use either 5-shot or 10-shot versions.
"""

# =============================================================================
# SINGLE-HOP EXAMPLES (10 total, first 5 are most diverse)
# =============================================================================
# Ordered to maximize diversity in the first 5 examples
# Each covers a different relation type (r1):
#   5-shot: capital, country_of_origin, founder, currency, chief_executive_officer
#   10-shot: adds country_of_citizenship, developer, national_anthem, notable_work, central_bank

SINGLE_HOP_FEW_SHOTS_10 = [
    # --- First 5 (most diverse) ---
    # capital
    ("The capital of France is", "Paris"),
    # country of origin
    ("The country of origin of Toyota is", "Japan"),
    # founder
    ("The founder of Apple is", "Steve Jobs"),
    # currency
    ("The currency of the United Kingdom is", "Pound"),
    # chief executive officer
    ("The chief executive officer of Tesla is", "Elon Musk"),

    # --- Next 5 (additional diversity) ---
    # country of citizenship
    ("The country of citizenship of Napoleon Bonaparte is", "France"),
    # developer
    ("The developer of Windows is", "Microsoft"),
    # capital (different country)
    ("The capital of Japan is", "Tokyo"),
    # notable work
    ("The most notable work of Leonardo da Vinci is", "Mona Lisa"),
    # central bank
    ("The central bank of the United States is", "Federal Reserve"),
]

# 5-shot subset (maximum diversity)
SINGLE_HOP_FEW_SHOTS_5 = SINGLE_HOP_FEW_SHOTS_10[:5]

# Default to 10-shot
SINGLE_HOP_FEW_SHOTS = SINGLE_HOP_FEW_SHOTS_10


# =============================================================================
# TWO-HOP (NESTED) EXAMPLES (10 total, first 5 are most diverse)
# =============================================================================
# Ordered to maximize diversity in the SECOND relation type (r2):
#   5-shot r2 types: capital (x2), currency, country_of_citizenship (x2)
#   10-shot: adds currency, headquarters_location, notable_work
#
# Also varies r1 types:
#   country_of_citizenship, country_of_origin, screenwriter, mother,
#   chief_executive_officer, owner, central_bank, father

TWO_HOP_FEW_SHOTS_10 = [
    # --- First 5 (maximum r2 diversity) ---
    # r1=country_of_citizenship, r2=capital
    ("The capital of the country of citizenship of Napoleon Bonaparte is", "Paris"),
    # r1=country_of_citizenship, r2=currency
    ("The currency of the country of citizenship of William Shakespeare is", "Pound"),
    # r1=screenwriter, r2=country_of_citizenship
    ("The country of citizenship of the screenwriter of Pulp Fiction is", "United States"),
    # r1=country_of_origin, r2=capital
    ("The capital of the country of origin of Samsung is", "Seoul"),
    # r1=mother, r2=country_of_citizenship
    ("The country of citizenship of the mother of Prince William is", "United Kingdom"),

    # --- Next 5 (additional diversity) ---
    # r1=chief_executive_officer, r2=country_of_citizenship
    ("The country of citizenship of the chief executive officer of Tesla is", "United States"),
    # r1=country_of_citizenship, r2=currency (different person)
    ("The currency of the country of citizenship of Wolfgang Amadeus Mozart is", "Euro"),
    # r1=owner, r2=country_of_citizenship
    ("The country of citizenship of the owner of Twitter is", "United States"),
    # r1=central_bank, r2=headquarters_location
    ("The headquarters location of the central bank of the United States is", "Washington"),
    # r1=father, r2=notable_work
    ("The most notable work of the father of Luke Skywalker is", "Star Wars"),
]

# 5-shot subset (maximum r2 diversity)
TWO_HOP_FEW_SHOTS_5 = TWO_HOP_FEW_SHOTS_10[:5]

# Default to 10-shot
TWO_HOP_FEW_SHOTS = TWO_HOP_FEW_SHOTS_10


# =============================================================================
# FORMATTING FUNCTIONS
# =============================================================================

def format_few_shot_prompt(examples: list, query: str) -> str:
    """
    Format few-shot examples into a prompt string.

    Args:
        examples: List of (prompt, answer) tuples
        query: The actual query to answer

    Returns:
        Formatted prompt string with examples followed by the query
    """
    lines = []
    for prompt, answer in examples:
        lines.append(f"{prompt} {answer}.")
    lines.append(query)
    return "\n".join(lines)


def get_single_hop_prompt(query: str, num_shots: int = 5) -> str:
    """Get few-shot prompt for single-hop queries."""
    if num_shots == 5:
        examples = SINGLE_HOP_FEW_SHOTS_5
    elif num_shots == 10:
        examples = SINGLE_HOP_FEW_SHOTS_10
    else:
        examples = SINGLE_HOP_FEW_SHOTS_10[:num_shots]
    return format_few_shot_prompt(examples, query)


def get_two_hop_prompt(query: str, num_shots: int = 5) -> str:
    """Get few-shot prompt for two-hop queries."""
    if num_shots == 5:
        examples = TWO_HOP_FEW_SHOTS_5
    elif num_shots == 10:
        examples = TWO_HOP_FEW_SHOTS_10
    else:
        examples = TWO_HOP_FEW_SHOTS_10[:num_shots]
    return format_few_shot_prompt(examples, query)


def get_few_shot_prefix(task_type: str = "two_hop", num_shots: int = 5) -> str:
    """
    Get the few-shot prefix string (without the query).
    Useful for caching the KV cache of the prefix.

    Args:
        task_type: "single_hop" or "two_hop"
        num_shots: Number of shots (5 or 10)

    Returns:
        Few-shot prefix string ending with newline
    """
    if task_type == "single_hop":
        examples = SINGLE_HOP_FEW_SHOTS_5 if num_shots == 5 else SINGLE_HOP_FEW_SHOTS_10[:num_shots]
    else:
        examples = TWO_HOP_FEW_SHOTS_5 if num_shots == 5 else TWO_HOP_FEW_SHOTS_10[:num_shots]

    lines = []
    for prompt, answer in examples:
        lines.append(f"{prompt} {answer}.")
    return "\n".join(lines) + "\n"


# =============================================================================
# EXAMPLE USAGE AND TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("SINGLE-HOP FEW-SHOT PROMPT (5 shots)")
    print("=" * 80)
    query = "The performer of Imagine is"
    prompt = get_single_hop_prompt(query, num_shots=5)
    print(prompt)
    print()

    print("=" * 80)
    print("SINGLE-HOP FEW-SHOT PROMPT (10 shots)")
    print("=" * 80)
    prompt = get_single_hop_prompt(query, num_shots=10)
    print(prompt)
    print()

    print("=" * 80)
    print("TWO-HOP FEW-SHOT PROMPT (5 shots)")
    print("=" * 80)
    query = "The spouse of the performer of Imagine is"
    prompt = get_two_hop_prompt(query, num_shots=5)
    print(prompt)
    print()

    print("=" * 80)
    print("TWO-HOP FEW-SHOT PROMPT (10 shots)")
    print("=" * 80)
    prompt = get_two_hop_prompt(query, num_shots=10)
    print(prompt)
    print()

    print("=" * 80)
    print("FEW-SHOT PREFIX (for KV cache)")
    print("=" * 80)
    prefix = get_few_shot_prefix("two_hop", num_shots=5)
    print(repr(prefix))
