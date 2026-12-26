from fastapi import FastAPI

from src.agent import evaluate_receipt
from src.schemas import AuditDecision, Receipt

app = FastAPI(title="Receipt Policy Agent")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/audit", response_model=AuditDecision)
def audit(receipt: Receipt) -> AuditDecision:
    return evaluate_receipt(receipt)
