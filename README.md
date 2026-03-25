# Cashflo Hiring Challenge - Problem A

## Project Goal

This project converts an unstructured Accounts Payable policy into deterministic, machine-executable rules that can be validated, inspected, and executed against invoice data.

## What Was Built

The implementation delivers:
- a modular Python pipeline for parsing, extraction, validation, conflict detection, and execution
- a deterministic local extraction mode that does not depend on external API availability
- an optional live Gemini extraction path with batching, caching, and fallback behavior
- a Streamlit interface for uploading policy text and inspecting outputs
- structured JSON artifacts for extracted rules, invalid entries, conflicts, execution output, and logs

## Architecture

The pipeline is organized into the following stages:

1. Policy parsing and chunking
2. Rule extraction
3. Schema validation
4. Conflict detection
5. Rule execution
6. Output generation and UI inspection

### Modules

- [`src/chunker.py`](src/chunker.py): policy cleanup, section detection, clause chunking
- [`src/extractor.py`](src/extractor.py): deterministic extraction, optional Gemini extraction, batching, cache, fallback
- [`src/schemas.py`](src/schemas.py): structured rule and execution schema
- [`src/validator.py`](src/validator.py): payload and rule validation
- [`src/conflict_detector.py`](src/conflict_detector.py): conflict and overlap detection
- [`src/executor.py`](src/executor.py): rule execution on invoice payloads
- [`src/main.py`](src/main.py): CLI pipeline entrypoint
- [`src/streamlit_app.py`](src/streamlit_app.py): Streamlit interface

## Extraction Strategy

### Default mode

The default mode is deterministic local extraction. This keeps the project runnable under constrained provider quotas and makes the submission operational without requiring live API access.

### Optional live mode

An optional Gemini-based extraction path is included. It uses:
- batched clause extraction
- JSON-oriented response constraints
- retry and backoff behavior
- in-memory and on-disk cache reuse
- deterministic fallback on provider failure

## Rule Output Shape

Extracted rules are normalized into structured JSON with explicit executable fields such as:
- `rule_id`
- `source_clause`
- `source_text`
- `category`
- `description`
- `condition`
- `action`
- `exceptions`
- `priority`
- `confidence`

Optional fields include:
- `requires_justification`
- `notification`

Representative rule:

```json
{
  "rule_id": "AP-TWM-001",
  "source_clause": "2.2(c)",
  "source_text": "Escalate if invoice exceeds PO by >= 10%",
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
  "confidence": 0.95,
  "requires_justification": true,
  "notification": {
    "type": "email",
    "to": ["finance_controller"],
    "within_minutes": 15
  }
}
```

## Sample Input

Primary sample policy:
- [`data/raw/Sample_AP_Policy_Document.md`](data/raw/Sample_AP_Policy_Document.md)

Representative source clause:

```text
2.2(c) If the Invoice Total Amount exceeds the PO Amount by 10% or more, the invoice is escalated to the Finance Controller with a mandatory justification note.
```

## Sample Output

Generated artifacts are written to `output/`:
- `chunks.json`
- `rules.json`
- `invalid_rules.json`
- `conflicts.json`
- `execution_result.json`
- `debug_logs.json`
- `llm_cache.json`
- `streamlit_app.log`

Representative execution output:

```json
{
  "invoice_input": {
    "invoice_total": 1120000,
    "po_total": 1000000,
    "vendor_gstin_valid": false,
    "pan_gstin_match": false,
    "vendor_watchlist": true
  },
  "final_actions": [
    "ESCALATE_TO_FINANCE_CONTROLLER",
    "ROUTE_TO_DEPT_HEAD",
    "VALIDATE_GSTIN",
    "VALIDATE_PAN_GSTIN"
  ]
}
```

## Streamlit Behavior

The Streamlit application is intentionally minimal:
- policy editor starts empty
- deterministic local extraction is the default
- live Gemini extraction is optional
- detailed errors are written to `output/streamlit_app.log` rather than displayed in the UI

## Tech Stack

- Python
- Streamlit
- Pydantic
- Requests
- Orjson
- Rich
- Google Gemini REST API

## AI Tooling Used

AI-assisted development was used using OpenAI GPT and Codex for:
- architecture planning
- prompt design
- extraction scaffolding
- provider integration changes
- refactoring and UI simplification
- debugging fallback and quota-related issues

## What Was Achieved

- modular architecture aligned with parse → extract → validate → detect → execute flow
- deterministic schema suitable for rule-engine-style execution
- traceability from extracted rules back to source clauses
- local runnable mode independent of provider availability
- optional live LLM path with batching, caching, and fallback
- sample input/output support for review

## What Was Not Fully Achieved

- fully reliable live extraction under free-tier provider limits
- complete capture of every edge case and cross-reference in the sample policy
- semantic conflict reasoning beyond rule-shape comparison
- automated test coverage
- production-grade extraction coverage across all AP policy variants

## Current Constraints

- free-tier Gemini quotas are restrictive for repeated live runs
- deterministic local extraction remains heuristic rather than exhaustive
- executor expression support is intentionally limited
- conflict detection is structural rather than semantic

## Possible Future Work

- broader local extraction coverage for additional clause patterns
- stronger cross-reference handling across sections
- richer semantic validation and conflict analysis
- more expressive execution support for derived fields and formulas
- automated test suite
- provider-agnostic extraction adapters with stricter live response schemas
