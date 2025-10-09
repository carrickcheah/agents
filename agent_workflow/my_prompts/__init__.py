"""Agent prompts package.

This module loads system prompts from markdown files for use by customer service agents.
"""

from pathlib import Path


def _load_prompt(filename: str) -> str:
    """Load a prompt from a markdown file.

    Args:
        filename: Name of the markdown file (without path)

    Returns:
        The prompt content as a string with trailing whitespace removed
    """
    prompt_file = Path(__file__).parent / filename
    return prompt_file.read_text().strip()


# Load all prompts from markdown files
CLASSIFICATION_PROMPT = _load_prompt("CLASSIFICATION_PROMPT.md")
INFORMATION_PROMPT = _load_prompt("INFORMATION_PROMPT.md")
RETENTION_PROMPT = _load_prompt("RETENTION_PROMPT.md")
RETURN_PROMPT = _load_prompt("RETURN_PROMPT.md")


__all__ = [
    "CLASSIFICATION_PROMPT",
    "INFORMATION_PROMPT",
    "RETENTION_PROMPT",
    "RETURN_PROMPT",
]
