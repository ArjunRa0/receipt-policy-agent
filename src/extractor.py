"""Receipt image extraction adapter.

This boundary will be implemented with a vision model during Day 2.
"""

from pathlib import Path

from src.schemas import Receipt


def extract_receipt(image_path: str | Path) -> Receipt:
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Receipt image not found: {path}")

    raise NotImplementedError("Vision extraction is not implemented yet")
