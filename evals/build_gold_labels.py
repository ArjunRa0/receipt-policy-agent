import json
import re
from pathlib import Path
from typing import List

from src.guardrails import evaluate_guardrails, load_policy
from src.schemas import LineItem, ReceiptExtraction

METADATA_PATH = Path("data/cord_test/metadata.json")
GOLD_PATH = Path("evals/gold_labels.json")


def _parse_price(raw: str | None) -> float:
    if not raw:
        return 0.0
    cleaned = re.sub(r"[^\d.,]", "", str(raw)).replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def build_gold_labels(limit: int = 50) -> None:
    records = json.loads(METADATA_PATH.read_text(encoding="utf-8"))[:limit]
    policy = load_policy()
    gold = []

    for rec in records:
        gt_parse = rec["ground_truth"].get("gt_parse", {})
        raw_menu = gt_parse.get("menu", [])
        if isinstance(raw_menu, dict):
            raw_menu = [raw_menu]

        line_items: List[LineItem] = []
        for item in raw_menu:
            name = item.get("nm")
            if isinstance(name, list):
                name = " ".join(str(x) for x in name)
            price = _parse_price(item.get("price"))
            if name:
                line_items.append(LineItem(name=str(name), total_price=price))

        total_block = gt_parse.get("total", {})
        total_val = _parse_price(total_block.get("total_price"))
        sub_block = gt_parse.get("sub_total", {})
        tax_val = _parse_price(sub_block.get("tax_price"))

        # CORD-v2 often omits merchant names; provide a placeholder so gold labels
        # test spend caps, math checks, and restricted items cleanly.
        receipt = ReceiptExtraction(
            merchant="CORD_MERCHANT",
            line_items=line_items,
            tax=tax_val,
            total=total_val,
            confidence=1.0,
        )
        decision = evaluate_guardrails(receipt, policy=policy)

        gold.append({
            "id": rec["id"],
            "image_path": rec["image_path"],
            "expected_status": decision.status.value,
            "expected_rules": decision.triggered_rules,
            "ground_truth_total": total_val,
        })

    GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLD_PATH.write_text(json.dumps(gold, indent=2), encoding="utf-8")
    print(f"Wrote {len(gold)} gold labels to {GOLD_PATH}")


if __name__ == "__main__":
    build_gold_labels(limit=50)
