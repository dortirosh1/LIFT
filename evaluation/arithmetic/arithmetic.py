"""
Synthetic arithmetic expressions for the arithmetic benchmark.

Generates arithmetic expressions that a model must evaluate step by step.
Expressions are of the form: N_1 op_1 N_2 op_2 N_3 ... = result

Key features:
- Configurable expression length with exponential decay distribution
- Two evaluation modes: standard math precedence (default) and left-to-right
- Optional parentheses (non-recursive and recursive modes)
- Chain-of-thought (CoT) step generation
"""

from typing import List, Dict, Tuple, Any
from torch.utils.data import Dataset
from copy import deepcopy
import random


ANSWER_PREFIX = "= "
COT_PREFIX = "Steps: "


class ArithmeticDataset(Dataset):
    """
    Dataset that generates random arithmetic expressions online.

    Output format (simple):
        Query: "3 + 5 * 2 - 1 ="
        Label: "12"

    With CoT:
        Query: "3 + 5 * 2 - 1 ="
        CoT: "5 * 2 = 10; 3 + 10 = 13; 13 - 1 = 12"
        Label: "12"
    """

    def __init__(
        self,
        # Length distribution
        min_length: int = 2,
        max_length: int = 10,
        length_decay: float = 0.7,
        # Number range
        min_val: int = 0,
        max_val: int = 9,
        # Operations
        op_types: List[str] = None,
        # Evaluation mode
        use_precedence: bool = True,
        # Parentheses configuration
        use_parentheses: bool = False,
        recursive_parentheses: bool = False,
        parentheses_density: float = 0.3,
        # Output format
        cot_solution: bool = False,
        no_spaces: bool = False,  # If True, format as "3+5-2=" instead of "3 + 5 - 2 ="
        # Dataset control
        num_samples: int = None,
        seed: int = 1234,
        online: bool = True,
        data: List[Dict] = None,
    ):
        """
        Initialize the arithmetic dataset.

        Args:
            min_length: Minimum number of operands in expression
            max_length: Maximum number of operands in expression
            length_decay: Exponential decay factor (lower = more short examples)
            min_val: Minimum integer value for operands
            max_val: Maximum integer value for operands
            op_types: List of operators to use (default: ["+", "-", "*"])
            use_precedence: If True, use standard math precedence (* before +/-).
                          If False, evaluate strictly left-to-right.
            use_parentheses: Whether to add parentheses to expressions
            recursive_parentheses: Allow nested parentheses (if use_parentheses=True)
            parentheses_density: Probability of adding parentheses at each valid position
            cot_solution: Include step-by-step chain-of-thought solution
            num_samples: Number of samples (for offline generation)
            seed: Random seed
            online: If True, generate samples on-the-fly. If False, pre-generate.
            data: Pre-existing data (for dataset splitting)
        """
        if op_types is None:
            op_types = ["+", "-", "*"]

        assert min_length >= 2, "min_length must be at least 2"
        assert max_length >= min_length, "max_length must be >= min_length"
        assert 0 < length_decay <= 1, "length_decay must be in (0, 1]"
        assert all(op in ["+", "-", "*"] for op in op_types), "Invalid operator"

        self.min_length = min_length
        self.max_length = max_length
        self.length_decay = length_decay
        self.min_val = min_val
        self.max_val = max_val
        self.op_types = op_types
        self.use_precedence = use_precedence
        self.use_parentheses = use_parentheses
        self.recursive_parentheses = recursive_parentheses
        self.parentheses_density = parentheses_density
        self.cot_solution = cot_solution
        self.no_spaces = no_spaces
        self.num_samples = num_samples
        self.seed = seed

        # Precompute length distribution weights
        self._length_weights = [
            self.length_decay ** (k - self.min_length) for k in range(self.min_length, self.max_length + 1)
        ]

        self.data = None
        if not online:
            assert num_samples is not None or data is not None, "If not online, must provide num_samples or data"
            if data is not None:
                self.data = data
                self.num_samples = len(data)
            else:
                self._generate_offline_data(num_samples)

        self.pp_fn = lambda x: x
        random.seed(seed)

    def __len__(self) -> int:
        if self.data is not None:
            return len(self.data)
        elif self.num_samples is not None:
            return self.num_samples
        else:
            return 10_000_000_000  # Effectively infinite for online mode

    def _sample_length(self) -> int:
        """Sample expression length from exponentially decaying distribution."""
        return random.choices(range(self.min_length, self.max_length + 1), weights=self._length_weights)[0]

    def _generate_expression(self, length: int) -> List[str]:
        """
        Generate a random arithmetic expression as a list of tokens.

        Returns tokens like: ["3", "+", "5", "*", "2", "-", "1"]
        """
        numbers = [str(random.randint(self.min_val, self.max_val)) for _ in range(length)]
        operators = [random.choice(self.op_types) for _ in range(length - 1)]

        # Interleave numbers and operators
        tokens = []
        for i, num in enumerate(numbers):
            tokens.append(num)
            if i < len(operators):
                tokens.append(operators[i])

        return tokens

    def _add_parentheses_non_recursive(self, tokens: List[str]) -> List[str]:
        """
        Add non-nested parentheses to expression.

        Parentheses are added around sub-expressions with probability = parentheses_density.
        Non-recursive means no parentheses inside other parentheses.
        """
        if len(tokens) < 5:  # Need at least 3 numbers (5 tokens) for meaningful parens
            return tokens

        # Find number positions (indices of numbers in the token list)
        num_indices = [i for i, t in enumerate(tokens) if t.lstrip("-").isdigit()]

        if len(num_indices) < 3:  # Need at least 3 numbers for meaningful parens
            return tokens

        # Decide whether to add parentheses
        if random.random() > self.parentheses_density:
            return tokens

        result = tokens.copy()

        # Pick a random sub-expression to wrap (at least 2 numbers)
        # Start index: any number except the last
        start_num_idx = random.randint(0, len(num_indices) - 2)
        # End index: any number after start, but not the last (to leave something outside)
        end_num_idx = random.randint(start_num_idx + 1, min(start_num_idx + 2, len(num_indices) - 1))

        start_pos = num_indices[start_num_idx]
        end_pos = num_indices[end_num_idx]

        # Insert parentheses
        result.insert(start_pos, "(")
        result.insert(end_pos + 2, ")")  # +2: account for inserted '(' and position after number

        return result

    def _add_parentheses_recursive(self, tokens: List[str], depth: int = 0, max_depth: int = 2) -> List[str]:
        """
        Add potentially nested parentheses to expression.

        Probability of adding parens decreases with depth.
        """
        if len(tokens) < 5 or depth >= max_depth:
            return tokens

        # Adjusted probability based on depth
        adjusted_density = self.parentheses_density * (0.5**depth)

        if random.random() > adjusted_density:
            return tokens

        result = tokens.copy()

        # Find number positions (not inside existing parens at this level)
        num_indices = []
        paren_depth = 0
        for i, t in enumerate(result):
            if t == "(":
                paren_depth += 1
            elif t == ")":
                paren_depth -= 1
            elif paren_depth == 0 and t.lstrip("-").isdigit():
                num_indices.append(i)

        if len(num_indices) < 2:
            return result

        # Pick random range to wrap
        start_idx = random.randint(0, len(num_indices) - 2)
        end_idx = random.randint(start_idx + 1, len(num_indices) - 1)

        start_pos = num_indices[start_idx]
        end_pos = num_indices[end_idx]

        # Insert outer parentheses
        result.insert(start_pos, "(")
        result.insert(end_pos + 2, ")")

        # Recursively try to add parens inside
        # The inner expression is from start_pos+1 to end_pos+1 (adjusted for insertion)
        inner_start = start_pos + 1
        inner_end = end_pos + 2  # position of ')' we just inserted

        inner_tokens = result[inner_start:inner_end]
        if len(inner_tokens) >= 5:
            new_inner = self._add_parentheses_recursive(inner_tokens, depth + 1, max_depth)
            result = result[:inner_start] + new_inner + result[inner_end:]

        return result

    def _evaluate_left_to_right(self, tokens: List[str]) -> Tuple[int, List[str]]:
        """
        Evaluate expression strictly left-to-right, ignoring precedence.

        Returns (result, list_of_steps).
        """
        # Remove parentheses for left-to-right mode (they have no meaning)
        clean_tokens = [t for t in tokens if t not in "()"]

        if len(clean_tokens) == 1:
            return int(clean_tokens[0]), []

        steps = []
        result = int(clean_tokens[0])

        i = 1
        while i < len(clean_tokens):
            op = clean_tokens[i]
            operand = int(clean_tokens[i + 1])
            old_result = result

            if op == "+":
                result = result + operand
            elif op == "-":
                result = result - operand
            elif op == "*":
                result = result * operand

            steps.append(f"{old_result} {op} {operand} = {result}")
            i += 2

        return result, steps

    def _evaluate_with_precedence(self, tokens: List[str]) -> Tuple[int, List[str]]:
        """
        Evaluate expression with standard math precedence.

        Precedence order:
        1. Parentheses (highest)
        2. Multiplication
        3. Addition/Subtraction (left-to-right)

        Returns (result, list_of_steps).
        """
        steps = []

        def parse_tokens(toks: List[str]) -> Tuple[int, List[str]]:
            """Parse and evaluate tokens, handling parentheses recursively."""
            local_steps = []

            # First, handle parentheses
            while "(" in toks:
                # Find innermost parentheses
                start = -1
                for i, t in enumerate(toks):
                    if t == "(":
                        start = i
                    elif t == ")":
                        if start != -1:
                            # Extract and evaluate inner expression
                            inner = toks[start + 1 : i]
                            inner_result, inner_steps = parse_tokens(inner)
                            local_steps.extend(inner_steps)
                            # Replace parenthesized expression with result
                            toks = toks[:start] + [str(inner_result)] + toks[i + 1 :]
                            break
                else:
                    # Unmatched parentheses - shouldn't happen
                    break

            # Now handle multiplication (higher precedence)
            while "*" in toks:
                idx = toks.index("*")
                left = int(toks[idx - 1])
                right = int(toks[idx + 1])
                result = left * right
                local_steps.append(f"{left} * {right} = {result}")
                toks = toks[: idx - 1] + [str(result)] + toks[idx + 2 :]

            # Now handle addition and subtraction (left-to-right)
            while len(toks) > 1:
                # Find first + or -
                op_idx = None
                for i, t in enumerate(toks):
                    if t in ["+", "-"]:
                        op_idx = i
                        break

                if op_idx is None:
                    break

                left = int(toks[op_idx - 1])
                op = toks[op_idx]
                right = int(toks[op_idx + 1])

                if op == "+":
                    result = left + right
                else:
                    result = left - right

                local_steps.append(f"{left} {op} {right} = {result}")
                toks = toks[: op_idx - 1] + [str(result)] + toks[op_idx + 2 :]

            return int(toks[0]), local_steps

        result, steps = parse_tokens(tokens.copy())
        return result, steps

    def _evaluate(self, tokens: List[str]) -> Tuple[int, List[str]]:
        """
        Evaluate expression based on current mode setting.

        Returns (result, list_of_steps).
        """
        if self.use_precedence:
            return self._evaluate_with_precedence(tokens)
        else:
            return self._evaluate_left_to_right(tokens)

    def _tokens_to_string(self, tokens: List[str]) -> str:
        """Convert token list to expression string with proper spacing."""
        if self.no_spaces:
            # No spaces mode: "3+5-2" instead of "3 + 5 - 2"
            return "".join(tokens)

        # Standard mode with spaces around operators
        result = []
        for i, token in enumerate(tokens):
            if token in ["+", "-", "*"]:
                result.append(f" {token} ")
            elif token == "(":
                result.append("(")
            elif token == ")":
                result.append(")")
            else:
                result.append(token)
        return "".join(result)

    def get_sample(self, idx: int) -> Dict[str, Any]:
        """Generate a single sample."""
        if self.data is not None:
            return self.data[idx]

        # Sample expression length
        length = self._sample_length()

        # Generate base expression
        tokens = self._generate_expression(length)

        # Optionally add parentheses
        if self.use_parentheses:
            if self.recursive_parentheses:
                tokens = self._add_parentheses_recursive(tokens)
            else:
                tokens = self._add_parentheses_non_recursive(tokens)

        # Evaluate
        result, steps = self._evaluate(tokens)

        # Format output
        expr_str = self._tokens_to_string(tokens)
        if self.no_spaces:
            query = f"{expr_str}="
        else:
            query = f"{expr_str} ="
        label = str(result)

        output = {
            "query": query,
            "labels": label,
        }

        if self.cot_solution:
            cot = "; ".join(steps) if steps else f"{result}"
            output["cot_solution"] = f"{COT_PREFIX}{cot}"

        return output

    def _generate_offline_data(self, num_samples: int):
        """Pre-generate dataset samples."""
        print(f"Generating {num_samples} arithmetic samples offline...")

        observed = set()
        data = []

        attempts = 0
        max_attempts = num_samples * 10

        while len(data) < num_samples and attempts < max_attempts:
            sample = self.get_sample(0)
            query = sample["query"]

            if query not in observed:
                data.append(sample)
                observed.add(query)

            attempts += 1

        if len(data) < num_samples:
            print(f"Warning: Could only generate {len(data)} unique samples")

        self.data = data
        print(f"Generated {len(self.data)} unique samples")

    def __getitem__(self, idx):
        if isinstance(idx, int):
            return self.pp_fn(self.get_sample(idx))
        else:
            return [self.pp_fn(self.get_sample(i)) for i in idx]

    def map(self, function: callable, **kwargs):
        """
        Apply preprocessing function to samples (like HuggingFace datasets).
        """
        self.pp_fn = function
        return self

    def select(self, indices: List[int]) -> "ArithmeticDataset":
        """Return a view of the dataset restricted to specified indices."""
        clone = deepcopy(self)
        if self.data is not None:
            clone.data = [self.data[i] for i in indices]
        return clone
