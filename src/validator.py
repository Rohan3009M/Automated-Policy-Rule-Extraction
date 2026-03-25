from __future__ import annotations

from typing import Iterable, List, Tuple

from pydantic import ValidationError

from schemas import Rule, RuleExtractionResponse


def validate_rule_dict(rule_dict: dict) -> Tuple[bool, Rule | None, List[str]]:
    """
    Validate a single raw rule dict against the Pydantic Rule schema.

    Returns:
        (is_valid, parsed_rule_or_none, list_of_errors)
    """
    try:
        parsed_rule = Rule.model_validate(rule_dict)
        return True, parsed_rule, []
    except ValidationError as exc:
        errors = []
        for err in exc.errors():
            loc = " -> ".join(str(x) for x in err.get("loc", []))
            msg = err.get("msg", "Unknown validation error")
            errors.append(f"{loc}: {msg}")
        return False, None, errors


def validate_extraction_response(payload: dict) -> Tuple[bool, RuleExtractionResponse | None, List[str]]:
    """
    Validate the full LLM response payload.

    Expected shape:
    {
        "rules": [ ... ]
    }
    """
    try:
        parsed = RuleExtractionResponse.model_validate(payload)
        return True, parsed, []
    except ValidationError as exc:
        errors = []
        for err in exc.errors():
            loc = " -> ".join(str(x) for x in err.get("loc", []))
            msg = err.get("msg", "Unknown validation error")
            errors.append(f"{loc}: {msg}")
        return False, None, errors


def check_duplicate_rule_ids(rules: Iterable[Rule]) -> List[str]:
    """
    Detect duplicate rule IDs.
    """
    seen = set()
    duplicates = set()

    for rule in rules:
        if rule.rule_id in seen:
            duplicates.add(rule.rule_id)
        seen.add(rule.rule_id)

    return [f"Duplicate rule_id found: {rule_id}" for rule_id in sorted(duplicates)]


def check_empty_executable_parts(rules: Iterable[Rule]) -> List[str]:
    """
    Extra guardrails beyond schema validation.
    """
    issues: List[str] = []

    for rule in rules:
        if not rule.description.strip():
            issues.append(f"{rule.rule_id}: description is empty")

        if not rule.source_clause.strip():
            issues.append(f"{rule.rule_id}: source_clause is empty")

        if not rule.source_text.strip():
            issues.append(f"{rule.rule_id}: source_text is empty")

        if not rule.condition.operands:
            issues.append(f"{rule.rule_id}: condition has no operands")

    return issues


def validate_rules(rules: Iterable[Rule]) -> Tuple[bool, List[str]]:
    """
    Validate a list of already-parsed Rule objects using extra logical checks.

    Returns:
        (is_valid, issues)
    """
    issues: List[str] = []
    rules = list(rules)

    issues.extend(check_duplicate_rule_ids(rules))
    issues.extend(check_empty_executable_parts(rules))

    return len(issues) == 0, issues


def validate_raw_rules(rule_dicts: List[dict]) -> Tuple[List[Rule], List[dict]]:
    """
    Validate a list of raw rule dictionaries one by one.

    Returns:
        valid_rules: List[Rule]
        invalid_rules: List[dict] where each item contains the raw input + errors
    """
    valid_rules: List[Rule] = []
    invalid_rules: List[dict] = []

    for idx, raw_rule in enumerate(rule_dicts, start=1):
        is_valid, parsed_rule, errors = validate_rule_dict(raw_rule)

        if is_valid and parsed_rule is not None:
            valid_rules.append(parsed_rule)
        else:
            invalid_rules.append(
                {
                    "index": idx,
                    "raw_rule": raw_rule,
                    "errors": errors,
                }
            )

    is_valid_list, issues = validate_rules(valid_rules)
    if not is_valid_list:
        invalid_rules.append(
            {
                "index": "logical_checks",
                "raw_rule": None,
                "errors": issues,
            }
        )

    return valid_rules, invalid_rules


# Testing with a sample rule dict
if __name__ == "__main__":
    sample = {
        "rule_id": "AP-TWM-001",
        "source_clause": "Section 2.2(c)",
        "source_text": "Escalate invoice if amount exceeds PO by >= 10%",
        "category": "three_way_match",
        "description": "Escalate invoice if amount exceeds PO by 10% or more",
        "condition": {
            "operator": "SINGLE",
            "operands": [
                {
                    "field": "invoice_total",
                    "op": ">=",
                    "value": "po_total * 1.10"
                }
            ]
        },
        "action": "ESCALATE_TO_FINANCE_CONTROLLER",
        "exceptions": [],
        "priority": 1,
        "confidence": 0.95
    }

    print(validate_rule_dict(sample))