from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class DecisionStatus(str, Enum):
    AUTO_APPROVE = "auto_approve"
    ESCALATE = "escalate"
    FLAG_VIOLATION = "flag_violation"


class LineItem(BaseModel):
    name: str = Field(..., description="Item description from the receipt")
    quantity: float = Field(default=1.0, ge=0)
    unit_price: Optional[float] = Field(default=None, ge=0)
    total_price: float = Field(..., ge=0)


class ReceiptExtraction(BaseModel):
    merchant: Optional[str] = Field(default=None, description="Merchant or vendor name")
    date: Optional[str] = Field(default=None, description="Receipt date in YYYY-MM-DD format if available")
    currency: str = Field(default="USD")
    line_items: List[LineItem] = Field(default_factory=list)
    subtotal: Optional[float] = Field(default=None, ge=0)
    tax: Optional[float] = Field(default=0.0, ge=0)
    total: float = Field(..., ge=0)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class AuditDecision(BaseModel):
    status: DecisionStatus
    triggered_rules: List[str] = Field(default_factory=list)
    reasoning: str
    overridden_by_guardrail: bool = False
