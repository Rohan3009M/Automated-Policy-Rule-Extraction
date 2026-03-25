from __future__ import annotations

from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator


AllowedOperator = Literal["==", "!=", ">", "<", ">=", "<="]
AllowedLogicalOperator = Literal["AND", "OR", "SINGLE"]
AllowedCategory = Literal[
    "three_way_match",
    "compliance_tax",
    "approval_matrix",
    "deviation_handling",
]
AllowedAction = Literal[
    "AUTO_APPROVE",
    "ROUTE_TO_DEPT_HEAD",
    "ESCALATE_TO_FINANCE_CONTROLLER",
    "ESCALATE_TO_CFO",
    "HOLD_INVOICE",
    "REJECT_INVOICE",
    "FLAG_UNDER_INVOICING",
    "FLAG_RATE_MISMATCH",
    "FLAG_GRN_DATE_ISSUE",
    "ROUTE_TO_PROCUREMENT",
    "VALIDATE_GSTIN",
    "VALIDATE_PAN_GSTIN",
    "CHECK_TAX_STRUCTURE",
    "CHECK_TOTAL_RECONCILIATION",
]


class Operand(BaseModel):
    """
    Smallest executable condition unit.

    Example:
    {
        "field": "invoice_total",
        "op": ">=",
        "value": "po_total * 1.10"
    }
    """

    field: str = Field(..., min_length=1)
    op: AllowedOperator
    value: Union[str, int, float, bool]

    @field_validator("field")
    @classmethod
    def validate_field(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("field cannot be empty")
        return value


class Condition(BaseModel):
    """
    Supports a single condition or grouped conditions.

    Example:
    {
        "operator": "SINGLE",
        "operands": [{"field": "invoice_total", "op": ">", "value": 100000}]
    }
    """

    operator: AllowedLogicalOperator
    operands: List[Operand] = Field(default_factory=list)

    @field_validator("operands")
    @classmethod
    def validate_operands(cls, value: List[Operand]) -> List[Operand]:
        if not value:
            raise ValueError("condition must contain at least one operand")
        return value


class NotificationConfig(BaseModel):
    """
    Optional notification metadata for a rule.
    """

    type: str = Field(..., min_length=1)
    to: List[str] = Field(default_factory=list)
    within_minutes: Optional[int] = Field(default=None, ge=0)

    @field_validator("type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("notification type cannot be empty")
        return value

    @field_validator("to")
    @classmethod
    def clean_to(cls, value: List[str]) -> List[str]:
        return [item.strip() for item in value if item and item.strip()]


class Rule(BaseModel):
    """
    Main structured rule object extracted from the policy.
    """

    rule_id: str = Field(..., min_length=1)
    source_clause: str = Field(..., min_length=1)
    source_text: str = Field(..., min_length=1)

    category: AllowedCategory
    description: str = Field(..., min_length=1)
    condition: Condition
    action: AllowedAction

    exceptions: List[str] = Field(default_factory=list)
    priority: int = Field(default=1, ge=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    requires_justification: bool = Field(default=False)
    notification: Optional[NotificationConfig] = Field(default=None)

    metadata: Optional[dict] = Field(
        default=None,
        description="Optional extra context like section title, notes, or parser info.",
    )

    @field_validator("rule_id", "source_clause", "source_text", "description")
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value cannot be empty")
        return value

    @field_validator("exceptions")
    @classmethod
    def clean_exceptions(cls, value: List[str]) -> List[str]:
        return [item.strip() for item in value if item and item.strip()]


class RuleExtractionResponse(BaseModel):
    """
    Expected LLM response shape.
    """

    rules: List[Rule] = Field(default_factory=list)


class PolicyChunk(BaseModel):
    """
    Represents one chunk/clause from the source policy document.
    """

    source_clause: str = Field(..., min_length=1)
    section_title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)

    @field_validator("source_clause", "section_title", "text")
    @classmethod
    def clean_text_fields(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("chunk field cannot be empty")
        return value


class ConflictRecord(BaseModel):
    """
    Simple overlap/conflict representation between extracted rules.
    """

    conflict_type: str = Field(..., min_length=1)
    rule_ids: List[str] = Field(..., min_length=2)
    note: str = Field(..., min_length=1)

    @field_validator("rule_ids")
    @classmethod
    def validate_rule_ids(cls, value: List[str]) -> List[str]:
        cleaned = [item.strip() for item in value if item and item.strip()]
        if len(cleaned) < 2:
            raise ValueError("at least two rule_ids are required for a conflict")
        return cleaned


class RuleExecutionResult(BaseModel):
    """
    Result for one rule against one invoice payload.
    """

    rule_id: str
    status: Literal["triggered", "not_triggered", "error"]
    reason: str


class ExecutionSummary(BaseModel):
    """
    Overall execution output.
    """

    invoice_input: dict
    results: List[RuleExecutionResult] = Field(default_factory=list)
    final_actions: List[str] = Field(default_factory=list)
