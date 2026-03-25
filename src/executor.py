from __future__ import annotations

from typing import Any, Dict, List

from schemas import ExecutionSummary, Rule, RuleExecutionResult


def evaluate_operand(operand, invoice: Dict[str, Any]) -> bool:
    """
    Evaluate a single operand against invoice data.
    """
    field_value = invoice.get(operand.field)

    if field_value is None:
        return False

    value = operand.value

    # Handle expression like "po_total * 1.10"
    if isinstance(value, str) and "*" in value:
        try:
            left, right = value.split("*")
            left = left.strip()
            right = float(right.strip())
            base = invoice.get(left)
            if base is None:
                return False
            value = base * right
        except Exception:
            return False

    try:
        if operand.op == "==":
            return field_value == value
        elif operand.op == "!=":
            return field_value != value
        elif operand.op == ">":
            return field_value > value
        elif operand.op == "<":
            return field_value < value
        elif operand.op == ">=":
            return field_value >= value
        elif operand.op == "<=":
            return field_value <= value
    except Exception:
        return False

    return False


def evaluate_condition(condition, invoice: Dict[str, Any]) -> bool:
    """
    Evaluate full condition (AND / OR / SINGLE)
    """
    results = [evaluate_operand(op, invoice) for op in condition.operands]

    if condition.operator == "SINGLE":
        return results[0]

    if condition.operator == "AND":
        return all(results)

    if condition.operator == "OR":
        return any(results)

    return False


def execute_rules(rules: List[Rule], invoice: Dict[str, Any]) -> ExecutionSummary:
    """
    Run all rules on given invoice
    """
    results: List[RuleExecutionResult] = []
    triggered_actions: List[str] = []

    for rule in rules:
        try:
            is_triggered = evaluate_condition(rule.condition, invoice)

            if is_triggered:
                results.append(
                    RuleExecutionResult(
                        rule_id=rule.rule_id,
                        status="triggered",
                        reason=f"Condition matched for rule {rule.rule_id}",
                    )
                )
                triggered_actions.append(rule.action)
            else:
                results.append(
                    RuleExecutionResult(
                        rule_id=rule.rule_id,
                        status="not_triggered",
                        reason="Condition not satisfied",
                    )
                )

        except Exception as e:
            results.append(
                RuleExecutionResult(
                    rule_id=rule.rule_id,
                    status="error",
                    reason=str(e),
                )
            )

    return ExecutionSummary(
        invoice_input=invoice,
        results=results,
        final_actions=list(set(triggered_actions)),
    )


if __name__ == "__main__":
    from schemas import Condition, Operand

    sample_rules = [
        Rule(
            rule_id="AP-TWM-001",
            source_clause="2.2(c)",
            source_text="Escalate if invoice exceeds PO by >= 10%",
            category="three_way_match",
            description="Escalate invoice if amount exceeds PO by 10%",
            condition=Condition(
                operator="SINGLE",
                operands=[
                    Operand(field="invoice_total", op=">=", value="po_total * 1.10")
                ],
            ),
            action="ESCALATE_TO_FINANCE_CONTROLLER",
            exceptions=[],
            priority=1,
            confidence=0.95,
        )
    ]

    sample_invoice = {
        "invoice_total": 1120000,
        "po_total": 1000000,
    }

    result = execute_rules(sample_rules, sample_invoice)

    print(result.model_dump())