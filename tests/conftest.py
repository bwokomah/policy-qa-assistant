import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent


def normalize(text: str) -> str:
    """Same idea as the grader: ignore Markdown symbols and extra spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[*#`_>-]", "", text)).strip()
