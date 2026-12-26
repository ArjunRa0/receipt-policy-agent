from src.guardrails import evaluate_guardrails
from src.schemas import AuditDecision, DecisionStatus, LineItem, ReceiptExtraction


def test_auto_approve_clean_receipt():
    receipt = ReceiptExtraction(
        merchant="Blue Bottle Coffee",
        date="2026-12-20",
        line_items=[LineItem(name="Latte", total_price=6.50)],
        tax=0.50,
        total=7.00,
        confidence=0.95,
    )
    decision = evaluate_guardrails(receipt)
    assert decision.status == DecisionStatus.AUTO_APPROVE
    assert decision.triggered_rules == []


def test_flag_restricted_alcohol_item():
    receipt = ReceiptExtraction(
        merchant="Corner Bistro",
        line_items=[
            LineItem(name="Burger", total_price=18.00),
            LineItem(name="Craft Beer IPA", total_price=9.00),
        ],
        tax=2.00,
        total=29.00,
        confidence=0.92,
    )
    decision = evaluate_guardrails(receipt)
    assert decision.status == DecisionStatus.FLAG_VIOLATION
    assert "restricted_item:beer" in decision.triggered_rules


def test_escalate_math_mismatch():
    receipt = ReceiptExtraction(
        merchant="Office Depot",
        line_items=[LineItem(name="Notebook", total_price=10.00)],
        tax=1.00,
        total=25.00,  # off by $14
        confidence=0.90,
    )
    decision = evaluate_guardrails(receipt)
    assert decision.status == DecisionStatus.ESCALATE
    assert "math_mismatch" in decision.triggered_rules


def test_escalate_above_auto_approve_cap():
    receipt = ReceiptExtraction(
        merchant="Delta Air Lines",
        line_items=[LineItem(name="Flight Ticket", total_price=320.00)],
        tax=0.0,
        total=320.00,
        confidence=0.98,
    )
    decision = evaluate_guardrails(receipt)
    assert decision.status == DecisionStatus.ESCALATE
    assert "exceeds_mandatory_escalation_cap" in decision.triggered_rules


def test_guardrail_overrides_permissive_llm_decision():
    receipt = ReceiptExtraction(
        merchant="Steakhouse",
        line_items=[LineItem(name="Red Wine Glass", total_price=16.00)],
        tax=1.50,
        total=17.50,
        confidence=0.95,
    )
    permissive_llm = AuditDecision(
        status=DecisionStatus.AUTO_APPROVE,
        triggered_rules=[],
        reasoning="Small meal expense under $75.",
    )
    final = evaluate_guardrails(receipt, llm_decision=permissive_llm)
    assert final.status == DecisionStatus.FLAG_VIOLATION
    assert final.overridden_by_guardrail is True
    assert "restricted_item:wine" in final.triggered_rules
