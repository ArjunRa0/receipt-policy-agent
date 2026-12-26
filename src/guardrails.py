from pathlib import Path
from typing import Dict, Any, List, Optional
import yaml

from src.schemas import AuditDecision, DecisionStatus, ReceiptExtraction


SEVERITY_ORDER = {
    DecisionStatus.AUTO_APPROVE: 0,
    DecisionStatus.ESCALATE: 1,
    DecisionStatus.FLAG_VIOLATION: 2,
}


def load_policy(policy_path: str | Path = "policies/expense_policy.yaml") -> Dict[str, Any]:
    with open(policy_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_guardrails(
    receipt: ReceiptExtraction,
    policy: Optional[Dict[str, Any]] = None,
    llm_decision: Optional[AuditDecision] = None,
) -> AuditDecision:
    """
    Runs deterministic policy checks on an extracted receipt.
    If an llm_decision is provided, guardrails can only escalate or flag (never downgrade severity).
    """
    cfg = policy or load_policy()
    thresholds = cfg["thresholds"]
    restricted = [kw.lower() for kw in cfg.get("restricted_keywords", [])]

    triggered_rules: List[str] = []
    guardrail_status = DecisionStatus.AUTO_APPROVE

    def bump_status(new_status: DecisionStatus) -> None:
        nonlocal guardrail_status
        if SEVERITY_ORDER[new_status] > SEVERITY_ORDER[guardrail_status]:
            guardrail_status = new_status

    # 1. Missing required merchant
    if not receipt.merchant or not receipt.merchant.strip():
        triggered_rules.append("missing_merchant")
        bump_status(DecisionStatus.ESCALATE)

    # 2. Low OCR / extraction confidence
    if receipt.confidence is not None and receipt.confidence < thresholds["min_extraction_confidence"]:
        triggered_rules.append("low_extraction_confidence")
        bump_status(DecisionStatus.ESCALATE)

    # 3. Restricted item keyword check (hard violation)
    for item in receipt.line_items:
        item_name_lower = item.name.lower()
        for kw in restricted:
            if kw in item_name_lower:
                triggered_rules.append(f"restricted_item:{kw}")
                bump_status(DecisionStatus.FLAG_VIOLATION)

    # 4. Math consistency check: sum(line_items) + tax ~= total
    if receipt.line_items:
        items_sum = sum(item.total_price for item in receipt.line_items)
        tax = receipt.tax or 0.0
        expected_total = items_sum + tax
        if abs(expected_total - receipt.total) > thresholds["math_mismatch_tolerance_usd"]:
            triggered_rules.append("math_mismatch")
            bump_status(DecisionStatus.ESCALATE)

    # 5. Spend threshold checks
    if receipt.total > thresholds["mandatory_escalation_usd"]:
        triggered_rules.append("exceeds_mandatory_escalation_cap")
        bump_status(DecisionStatus.ESCALATE)
    elif receipt.total > thresholds["auto_approve_max_usd"]:
        triggered_rules.append("exceeds_auto_approve_cap")
        bump_status(DecisionStatus.ESCALATE)

    # Merge with LLM decision if present (strictly preserve higher severity)
    if llm_decision is None:
        reasoning = (
            "Passed all deterministic policy checks."
            if not triggered_rules
            else f"Triggered deterministic rules: {', '.join(triggered_rules)}."
        )
        return AuditDecision(
            status=guardrail_status,
            triggered_rules=triggered_rules,
            reasoning=reasoning,
            overridden_by_guardrail=False,
        )

    final_status = llm_decision.status
    overridden = False
    if SEVERITY_ORDER[guardrail_status] > SEVERITY_ORDER[llm_decision.status]:
        final_status = guardrail_status
        overridden = True

    combined_rules = list(dict.fromkeys(llm_decision.triggered_rules + triggered_rules))
    reasoning = llm_decision.reasoning
    if overridden:
        reasoning = (
            f"{llm_decision.reasoning} "
            f"[Guardrail override -> {final_status.value}: {', '.join(triggered_rules)}]"
        )

    return AuditDecision(
        status=final_status,
        triggered_rules=combined_rules,
        reasoning=reasoning,
        overridden_by_guardrail=overridden,
    )
