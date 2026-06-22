"""Prompt builder example for code-generation tasks."""

from __future__ import annotations

from typing import Iterable


def format_retrieved_codes(retrieved_codes: Iterable[str]) -> str:
    """Format retrieved code snippets into a numbered block."""
    blocks = []
    for index, code in enumerate(retrieved_codes, start=1):
        blocks.append(f"# Example {index}\n{code.strip()}")
    return "\n\n".join(blocks) if blocks else "(No reference code found)"


def build_prompt(user_request: str, retrieved_codes: Iterable[str], project_style: str) -> str:
    """Build a structured prompt for code generation."""
    prompt = f"""
[System Role]
You are a code generation assistant.
Generate code following the project style.

[Project Style Guide]
{project_style}

[Reference Code Examples]
{format_retrieved_codes(retrieved_codes)}

[User Request]
{user_request}

[Output Requirements]
- Follow the coding style above
- Include error handling
- Add type hints
- Write docstrings
""".strip()
    return prompt


if __name__ == "__main__":
    demo_style = "Use snake_case, small functions, and explicit return types."
    demo_codes = [
        "def add(a: int, b: int) -> int:\n    return a + b",
        "def safe_div(a: float, b: float) -> float:\n    if b == 0:\n        raise ValueError('b cannot be 0')\n    return a / b",
    ]
    demo_request = "Write a function that calculates moving average for a list of floats."

    print(build_prompt(demo_request, demo_codes, demo_style))
