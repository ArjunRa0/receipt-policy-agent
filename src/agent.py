from pathlib import Path

from src.guardrails import audit_receipt, load_policy
from src.schemas import AuditDecision, Receipt


DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "policies" / "expense_policy.yaml"


def evaluate_receipt(receipt: Receipt, policy_path: str | Path = DEFAULT_POLICY_PATH) -> AuditDecision:
    policy = load_policy(policy_path)
    return audit_receipt(receipt, policy)
