from __future__ import annotations

from typing import List, Tuple

from schemas import ConflictRecord, Operand, Rule


def normalize_value(value) -> str:
    """
    Convert values to comparable strings.
    """
    if isinstance(value, (int, float, bool)):
        return str(value)
    return str(value).strip().lower()


def normalize_operand(operand: Operand) -> Tuple[str, str, str]:
    """
    Convert an operand into a normalized comparable tuple.
    """
    return (
        operand.field.strip().lower(),
        operand.op.strip(),
        normalize_value(operand.value),
    )


def rules_have_same_condition(rule_a: Rule, rule_b: Rule) -> bool:
    """
    Checks whether two rules have effectively the same condition structure.
    """
    if rule_a.condition.operator != rule_b.condition.operator:
        return False

    ops_a = sorted(normalize_operand(op) for op in rule_a.condition.operands)
    ops_b = sorted(normalize_operand(op) for op in rule_b.condition.operands)

    return ops_a == ops_b


def detect_action_conflicts(rules: List[Rule]) -> List[ConflictRecord]:
    """
    Detect rules with same condition but different actions.
    """
    conflicts: List[ConflictRecord] = []

    for i in range(len(rules)):
        for j in range(i + 1, len(rules)):
            rule_a = rules[i]
            rule_b = rules[j]

            if rules_have_same_condition(rule_a, rule_b) and rule_a.action != rule_b.action:
                conflicts.append(
                    ConflictRecord(
                        conflict_type="same_condition_different_action",
                        rule_ids=[rule_a.rule_id, rule_b.rule_id],
                        note=(
                            f"Rules {rule_a.rule_id} and {rule_b.rule_id} "
                            f"share the same condition but have different actions: "
                            f"{rule_a.action} vs {rule_b.action}"
                        ),
                    )
                )

    return conflicts


def is_watchlist_rule(rule: Rule) -> bool:
    """
    Detect if a rule explicitly references watchlist vendor logic.
    """
    for operand in rule.condition.operands:
        if operand.field.strip().lower() in {"vendor_watchlist", "is_watchlist"}:
            return True

    text_blob = " ".join(
        [
            rule.description.lower(),
            rule.source_text.lower(),
            " ".join(rule.exceptions).lower(),
        ]
    )

    return "watchlist" in text_blob


def is_approval_rule(rule: Rule) -> bool:
    """
    Detect if rule belongs to approval routing.
    """
    return rule.category == "approval_matrix" or rule.action in {
        "AUTO_APPROVE",
        "ROUTE_TO_DEPT_HEAD",
        "ESCALATE_TO_FINANCE_CONTROLLER",
        "ESCALATE_TO_CFO",
    }


def detect_watchlist_overlaps(rules: List[Rule]) -> List[ConflictRecord]:
    """
    Detect when a watchlist approval rule overlaps with a normal amount-based approval rule.
    This is often not a true contradiction, but an override/precedence case.
    """
    conflicts: List[ConflictRecord] = []

    watchlist_rules = [rule for rule in rules if is_watchlist_rule(rule) and is_approval_rule(rule)]
    normal_approval_rules = [rule for rule in rules if not is_watchlist_rule(rule) and is_approval_rule(rule)]

    for w_rule in watchlist_rules:
        for a_rule in normal_approval_rules:
            conflicts.append(
                ConflictRecord(
                    conflict_type="overlap_with_exception",
                    rule_ids=[w_rule.rule_id, a_rule.rule_id],
                    note=(
                        f"Watchlist approval rule {w_rule.rule_id} may override "
                        f"general approval rule {a_rule.rule_id}. "
                        f"Precedence should be defined explicitly."
                    ),
                )
            )

    return conflicts


def deduplicate_conflicts(conflicts: List[ConflictRecord]) -> List[ConflictRecord]:
    """
    Remove duplicate conflict records.
    """
    seen = set()
    unique_conflicts: List[ConflictRecord] = []

    for conflict in conflicts:
        key = (
            conflict.conflict_type,
            tuple(sorted(conflict.rule_ids)),
            conflict.note.strip().lower(),
        )
        if key not in seen:
            seen.add(key)
            unique_conflicts.append(conflict)

    return unique_conflicts


def detect_conflicts(rules: List[Rule]) -> List[ConflictRecord]:
    """
    Main entry point for conflict detection.
    """
    conflicts: List[ConflictRecord] = []
    conflicts.extend(detect_action_conflicts(rules))
    conflicts.extend(detect_watchlist_overlaps(rules))

    return deduplicate_conflicts(conflicts)


if __name__ == "__main__":
    from schemas import Condition

    sample_rules = [
        Rule(
            rule_id="AP-APR-001",
            source_clause="4.1",
            source_text="Up to INR 1L auto-approve",
            category="approval_matrix",
            description="Auto approve invoices up to INR 1 lakh",
            condition=Condition(
                operator="SINGLE",
                operands=[
                    Operand(field="invoice_total", op="<=", value=100000)
                ],
            ),
            action="AUTO_APPROVE",
            exceptions=[],
            priority=1,
            confidence=0.98,
        ),
        Rule(
            rule_id="AP-APR-002",
            source_clause="4.5",
            source_text="Watchlist vendors always require Department Head approval",
            category="approval_matrix",
            description="Watchlist vendors always require Dept Head approval",
            condition=Condition(
                operator="SINGLE",
                operands=[
                    Operand(field="vendor_watchlist", op="==", value=True)
                ],
            ),
            action="ROUTE_TO_DEPT_HEAD",
            exceptions=[],
            priority=1,
            confidence=0.99,
        ),
    ]

    conflicts = detect_conflicts(sample_rules)

    for conflict in conflicts:
        print(conflict.model_dump())