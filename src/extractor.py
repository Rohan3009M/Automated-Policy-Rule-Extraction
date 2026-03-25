from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from dotenv import load_dotenv
import requests

from schemas import PolicyChunk, Rule
from validator import validate_extraction_response, validate_raw_rules

load_dotenv()

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "extract_rules.txt"
GEMINI_API_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
EXTRACTION_CACHE: dict[tuple[str, str, float, int], str] = {}
CACHE_PATH = Path(__file__).resolve().parent.parent / "output" / "llm_cache.json"


class RuleExtractor:
    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        max_retries: int = 3,
        use_mock: bool | None = None,
        fallback_to_mock: bool = True,
        max_tokens: int = 2000,
        max_workers: int = 1,
        api_key: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.fallback_to_mock = fallback_to_mock
        self.max_tokens = max_tokens
        self.max_workers = max_workers

        env_mock = os.getenv("USE_MOCK_LLM", "false").strip().lower() == "true"
        self.use_mock = env_mock if use_mock is None else use_mock

        self.prompt_template = self._load_prompt_template()
        self.disk_cache = self._load_disk_cache()

    def _load_prompt_template(self) -> str:
        if not PROMPT_PATH.exists():
            raise FileNotFoundError(f"Prompt file not found: {PROMPT_PATH}")
        return PROMPT_PATH.read_text(encoding="utf-8")

    def _format_clauses(self, chunks: List[PolicyChunk]) -> str:
        return "\n\n".join(
            [
                "\n".join(
                    [
                        f"SOURCE_CLAUSE: {chunk.source_clause}",
                        f"SECTION_TITLE: {chunk.section_title}",
                        f"TEXT: {chunk.text}",
                    ]
                )
                for chunk in chunks
            ]
        )

    def _build_prompt(self, chunk: PolicyChunk) -> str:
        return self._build_prompt_for_chunks([chunk])

    def _build_prompt_for_chunks(self, chunks: List[PolicyChunk]) -> str:
        prompt = self.prompt_template
        prompt = prompt.replace("{{clauses}}", self._format_clauses(chunks))
        return prompt

    def _load_disk_cache(self) -> Dict[str, str]:
        if not CACHE_PATH.exists():
            return {}
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_disk_cache(self) -> None:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(
            json.dumps(self.disk_cache, indent=2),
            encoding="utf-8",
        )

    def _extract_json_text(self, raw_text: str) -> str:
        raw_text = raw_text.strip()

        if raw_text.startswith("```"):
            lines = raw_text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            raw_text = "\n".join(lines).strip()

        if raw_text.lower().startswith("json"):
            raw_text = raw_text[4:].strip()

        return raw_text

    def _call_llm(self, prompt: str) -> str:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY not found in environment variables")

        headers = {
            "x-goog-api-key": self.api_key,
            "content-type": "application/json",
        }
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": prompt,
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
                "responseMimeType": "application/json",
            },
        }

        response = requests.post(
            GEMINI_API_URL_TEMPLATE.format(model=self.model),
            headers=headers,
            json=payload,
            timeout=60,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            error_body = response.text
            raise requests.HTTPError(
                f"{exc} - {error_body}",
                response=response,
            ) from exc

        body = response.json()
        candidates = body.get("candidates", [])
        text_blocks: List[str] = []
        for candidate in candidates:
            content = candidate.get("content", {})
            parts = content.get("parts", [])
            for part in parts:
                if isinstance(part, dict) and "text" in part:
                    text_blocks.append(part.get("text", ""))
        if not text_blocks:
            raise ValueError(f"Gemini returned no text content: {body}")
        return "\n".join(text_blocks).strip()

    def _mock_payload_for_chunk(self, chunk: PolicyChunk) -> dict:
        """
        Deterministic mock outputs for local development/demo.
        Extend this as you add more policy chunks.
        """
        text = chunk.text.lower()
        section = chunk.section_title.lower()

        if "invoice date is in the future" in text or "future-dated invoice" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-BAS-001",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "deviation_handling",
                        "description": "Reject invoices dated after the processing date",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "invoice_date_in_future", "op": "==", "value": True}
                            ],
                        },
                        "action": "REJECT_INVOICE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.96,
                        "metadata": {"reason": "Future-Dated Invoice Not Permitted"},
                    }
                ]
            }

        if "handwritten invoices above inr 50,000" in text or ("handwritten invoice" in text and "50,000" in text):
            return {
                "rules": [
                    {
                        "rule_id": "AP-BAS-002",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "approval_matrix",
                        "description": "Route handwritten invoices above INR 50000 to Department Head for additional approval",
                        "condition": {
                            "operator": "AND",
                            "operands": [
                                {"field": "invoice_handwritten", "op": "==", "value": True},
                                {"field": "invoice_total", "op": ">", "value": 50000},
                            ],
                        },
                        "action": "ROUTE_TO_DEPT_HEAD",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.9,
                    }
                ]
            }

        if "duplicate invoice detection" in text or ("same invoice number" in text and "vendor gstin" in text and "held for review" in text):
            return {
                "rules": [
                    {
                        "rule_id": "AP-BAS-003",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "deviation_handling",
                        "description": "Hold duplicate invoices for review",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "invoice_duplicate", "op": "==", "value": True}
                            ],
                        },
                        "action": "HOLD_INVOICE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.94,
                        "metadata": {"flag": "Potential Duplicate"},
                    }
                ]
            }

        if "does not match any active po" in text or "invalid po reference" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-TWM-000",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Reject invoices with invalid purchase order references",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "po_valid", "op": "==", "value": False}
                            ],
                        },
                        "action": "REJECT_INVOICE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.97,
                        "metadata": {"reason": "Invalid PO Reference"},
                    }
                ]
            }

        if "within +/- 1% of the po amount" in text or ("within" in text and "1%" in text and "auto-approved" in text):
            return {
                "rules": [
                    {
                        "rule_id": "AP-TWM-010",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Auto approve invoices within one percent of PO amount",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "amount_variance_pct", "op": "<=", "value": 1}
                            ],
                        },
                        "action": "AUTO_APPROVE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.93,
                    }
                ]
            }

        if "more than 1% but less than 10%" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-TWM-011",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Route invoices with PO variance above one percent and below ten percent to Department Head",
                        "condition": {
                            "operator": "AND",
                            "operands": [
                                {"field": "amount_variance_pct", "op": ">", "value": 1},
                                {"field": "amount_variance_pct", "op": "<", "value": 10},
                            ],
                        },
                        "action": "ROUTE_TO_DEPT_HEAD",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.94,
                    }
                ]
            }

        # 1) amount exceeds PO by >= 10%
        if "exceeds po by >= 10%" in text or ("invoice" in text and "po" in text and "10%" in text):
            return {
                "rules": [
                    {
                        "rule_id": "AP-TWM-001",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Escalate invoice if amount exceeds PO by 10% or more",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {
                                    "field": "invoice_total",
                                    "op": ">=",
                                    "value": "po_total * 1.10",
                                }
                            ],
                        },
                        "action": "ESCALATE_TO_FINANCE_CONTROLLER",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.95,
                        "requires_justification": True,
                        "notification": {
                            "type": "email",
                            "to": ["finance_controller"],
                            "within_minutes": 15,
                        },
                    }
                ]
            }

        # 2) invoice amount must match PO amount
        if "invoice amount must match po amount" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-TWM-002",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Hold invoice when invoice amount does not match PO amount",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {
                                    "field": "invoice_total",
                                    "op": "!=",
                                    "value": "po_total",
                                }
                            ],
                        },
                        "action": "HOLD_INVOICE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.90,
                    }
                ]
            }

        if "less than the po amount by more than 5%" in text or "under-invoiced" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-TWM-012",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Flag invoices under PO amount by more than five percent",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "amount_variance_pct", "op": "<", "value": -5}
                            ],
                        },
                        "action": "FLAG_UNDER_INVOICING",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.92,
                    }
                ]
            }

        if "invoice quantity > po quantity" in text or "quantity exceeds po" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-TWM-020",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Hold invoices when invoice quantity exceeds PO quantity",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "invoice_qty_exceeds_po_qty", "op": "==", "value": True}
                            ],
                        },
                        "action": "HOLD_INVOICE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.95,
                    }
                ]
            }

        if "unit rate differs from the po unit rate by more than 2%" in text or "rate mismatch" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-TWM-021",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Flag rate mismatches above two percent and route to procurement",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "unit_rate_variance_pct", "op": ">", "value": 2}
                            ],
                        },
                        "action": "ROUTE_TO_PROCUREMENT",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.93,
                        "metadata": {"flag": "Rate Mismatch"},
                    }
                ]
            }

        if "no grn is found" in text or "awaiting grn" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-GRN-001",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Hold goods invoices when no GRN exists for the PO",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "grn_exists", "op": "==", "value": False}
                            ],
                        },
                        "action": "HOLD_INVOICE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.96,
                    }
                ]
            }

        if "grn date is after the invoice date" in text or "grn post-dated" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-GRN-002",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "three_way_match",
                        "description": "Flag post-dated GRN situations for review",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "grn_date_after_invoice_date", "op": "==", "value": True}
                            ],
                        },
                        "action": "FLAG_GRN_DATE_ISSUE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.94,
                    }
                ]
            }

        # 3) GSTIN validation
        if "gstin must be valid" in text or ("gstin" in text and "valid" in text):
            return {
                "rules": [
                    {
                        "rule_id": "AP-TAX-001",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "compliance_tax",
                        "description": "Validate vendor GSTIN before processing invoice",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {
                                    "field": "vendor_gstin_valid",
                                    "op": "==",
                                    "value": False,
                                }
                            ],
                        },
                        "action": "VALIDATE_GSTIN",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.96,
                    }
                ]
            }

        if "gstin registered in the vendor master" in text or "gstin mismatch" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-TAX-000",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "compliance_tax",
                        "description": "Reject invoices when GSTIN does not match vendor master",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "vendor_gstin_valid", "op": "==", "value": False}
                            ],
                        },
                        "action": "REJECT_INVOICE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.95,
                    }
                ]
            }

        # 4) PAN/GSTIN validation
        if "pan must match gstin" in text or ("pan" in text and "gstin" in text and "match" in text):
            return {
                "rules": [
                    {
                        "rule_id": "AP-TAX-002",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "compliance_tax",
                        "description": "Validate PAN and GSTIN consistency",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {
                                    "field": "pan_gstin_match",
                                    "op": "==",
                                    "value": False,
                                }
                            ],
                        },
                        "action": "VALIDATE_PAN_GSTIN",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.95,
                    }
                ]
            }

        if "total taxable amount + total tax amount must equal the grand total" in text or "tax calculation error" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-TAX-010",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "compliance_tax",
                        "description": "Check total reconciliation between taxable amount, tax, and grand total",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "tax_total_reconciled", "op": "==", "value": False}
                            ],
                        },
                        "action": "CHECK_TOTAL_RECONCILIATION",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.93,
                    }
                ]
            }

        if "cgst and sgst" in text or "igst" in text or "tax components do not match" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-TAX-011",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "compliance_tax",
                        "description": "Validate invoice tax structure based on supply type",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "tax_structure_valid", "op": "==", "value": False}
                            ],
                        },
                        "action": "CHECK_TAX_STRUCTURE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.92,
                    }
                ]
            }

        # 5) up to 1L auto approve
        if ("up to inr 1l" in text or "up to inr 1 lakh" in text or "up to 1l" in text) and "auto" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-APR-001",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "approval_matrix",
                        "description": "Auto approve invoices up to INR 1 lakh",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {
                                    "field": "invoice_total",
                                    "op": "<=",
                                    "value": 100000,
                                }
                            ],
                        },
                        "action": "AUTO_APPROVE",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.97,
                    }
                ]
            }

        # 6) 1L–10L Dept Head
        if ("1l–10l" in text or "1l-10l" in text or "1 lakh" in text) and "dept head" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-APR-002",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "approval_matrix",
                        "description": "Route invoices between INR 1 lakh and 10 lakh to Department Head",
                        "condition": {
                            "operator": "AND",
                            "operands": [
                                {"field": "invoice_total", "op": ">", "value": 100000},
                                {"field": "invoice_total", "op": "<=", "value": 1000000},
                            ],
                        },
                        "action": "ROUTE_TO_DEPT_HEAD",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.96,
                    }
                ]
            }

        # 7) 10L–50L Finance Controller
        if ("10l–50l" in text or "10l-50l" in text) and "finance controller" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-APR-003",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "approval_matrix",
                        "description": "Escalate invoices between INR 10 lakh and 50 lakh to Finance Controller",
                        "condition": {
                            "operator": "AND",
                            "operands": [
                                {"field": "invoice_total", "op": ">", "value": 1000000},
                                {"field": "invoice_total", "op": "<=", "value": 5000000},
                            ],
                        },
                        "action": "ESCALATE_TO_FINANCE_CONTROLLER",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.96,
                    }
                ]
            }

        # 8) >50L CFO
        if (">50l" in text or "above 50l" in text or ">50 lakh" in text or "above 50 lakh" in text) and "cfo" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-APR-004",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "approval_matrix",
                        "description": "Escalate invoices above INR 50 lakh to CFO",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {"field": "invoice_total", "op": ">", "value": 5000000}
                            ],
                        },
                        "action": "ESCALATE_TO_CFO",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.97,
                    }
                ]
            }

        # 9) watchlist override
        if "watchlist" in text and "dept head" in text:
            return {
                "rules": [
                    {
                        "rule_id": "AP-APR-005",
                        "source_clause": chunk.source_clause,
                        "source_text": chunk.text,
                        "category": "approval_matrix",
                        "description": "Watchlist vendors always require Department Head approval",
                        "condition": {
                            "operator": "SINGLE",
                            "operands": [
                                {
                                    "field": "vendor_watchlist",
                                    "op": "==",
                                    "value": True,
                                }
                            ],
                        },
                        "action": "ROUTE_TO_DEPT_HEAD",
                        "exceptions": [],
                        "priority": 1,
                        "confidence": 0.98,
                    }
                ]
            }

        # default: no rule
        return {"rules": []}

    def _mock_payload_for_chunks(self, chunks: List[PolicyChunk]) -> dict:
        rules: List[dict] = []
        for chunk in chunks:
            rules.extend(self._mock_payload_for_chunk(chunk).get("rules", []))
        return {"rules": rules}

    def _make_cache_key(self, prompt: str) -> tuple[tuple[str, str, float, int], str]:
        memory_key = (prompt, self.model, self.temperature, self.max_tokens)
        disk_key = sha256(
            f"{self.model}|{self.temperature}|{self.max_tokens}|{prompt}".encode("utf-8")
        ).hexdigest()
        return memory_key, disk_key

    def _get_payload_for_chunks(self, chunks: List[PolicyChunk]) -> Tuple[dict, str, str]:
        """
        Returns:
            payload, raw_response, mode
        """
        if self.use_mock:
            payload = self._mock_payload_for_chunks(chunks)
            return payload, json.dumps(payload), "mock"

        prompt = self._build_prompt_for_chunks(chunks)
        cache_key, disk_key = self._make_cache_key(prompt)
        cached_response = EXTRACTION_CACHE.get(cache_key) or self.disk_cache.get(disk_key)
        if cached_response is not None:
            payload = json.loads(self._extract_json_text(cached_response))
            EXTRACTION_CACHE[cache_key] = cached_response
            return payload, cached_response, "live_cache"

        raw_response = ""

        last_error = None
        for attempt in range(1, self.max_retries + 2):
            try:
                raw_response = self._call_llm(prompt)
                EXTRACTION_CACHE[cache_key] = raw_response
                self.disk_cache[disk_key] = raw_response
                self._save_disk_cache()
                cleaned_response = self._extract_json_text(raw_response)
                payload = json.loads(cleaned_response)
                return payload, raw_response, f"live_attempt_{attempt}"
            except Exception as exc:
                last_error = str(exc)
                if "429" in last_error:
                    time.sleep(min(2 ** attempt, 10))
                else:
                    time.sleep(1)

        if self.fallback_to_mock:
            payload = self._mock_payload_for_chunks(chunks)
            return payload, json.dumps(payload), f"mock_fallback_after_error: {last_error}"

        raise RuntimeError(last_error or "Unknown extraction error")

    def extract_from_chunk_batch(
        self, chunks: List[PolicyChunk]
    ) -> Tuple[List[Rule], List[dict], Dict[str, Any]]:
        """
        Extract rules from a batch of chunks.
        """
        try:
            payload, raw_response, mode = self._get_payload_for_chunks(chunks)

            is_valid_payload, parsed_payload, payload_errors = validate_extraction_response(payload)
            if not is_valid_payload or parsed_payload is None:
                return [], [
                    {
                        "index": "payload",
                        "raw_rule": payload,
                        "errors": payload_errors,
                    }
                ], {
                    "source_clause": chunks[0].source_clause if chunks else "",
                    "raw_response": raw_response,
                    "mode": mode,
                    "batch_size": len(chunks),
                }

            raw_rules = [rule.model_dump() for rule in parsed_payload.rules]
            valid_rules, invalid_rules = validate_raw_rules(raw_rules)

            return valid_rules, invalid_rules, {
                "source_clause": chunks[0].source_clause if chunks else "",
                "raw_response": raw_response,
                "mode": mode,
                "num_rules": len(valid_rules),
                "batch_size": len(chunks),
            }

        except Exception as exc:
            return [], [
                {
                    "index": "extract_from_chunk_batch",
                    "raw_rule": None,
                    "errors": [str(exc)],
                }
            ], {
                "source_clause": chunks[0].source_clause if chunks else "",
                "raw_response": "",
                "mode": "error",
                "batch_size": len(chunks),
            }

    def _group_chunks_into_batches(
        self,
        chunks: List[PolicyChunk],
        max_batch_chars: int = 5000,
        max_chunks_per_batch: int = 8,
    ) -> List[List[PolicyChunk]]:
        batches: List[List[PolicyChunk]] = []
        current_batch: List[PolicyChunk] = []
        current_chars = 0
        current_section = None

        for chunk in chunks:
            chunk_size = len(chunk.text) + len(chunk.source_clause) + len(chunk.section_title) + 32
            would_cross_section = current_section is not None and chunk.section_title != current_section
            would_exceed_limits = (
                current_batch
                and (
                    current_chars + chunk_size > max_batch_chars
                    or len(current_batch) >= max_chunks_per_batch
                    or would_cross_section
                )
            )

            if would_exceed_limits:
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
                current_section = None

            current_batch.append(chunk)
            current_chars += chunk_size
            current_section = chunk.section_title

        if current_batch:
            batches.append(current_batch)

        return batches

    def extract_from_chunks(
        self,
        chunks: List[PolicyChunk],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> Tuple[List[Rule], List[dict], List[dict]]:
        all_valid_rules: List[Rule] = []
        all_invalid_rules: List[dict] = []
        debug_logs: List[dict] = []

        if not chunks:
            return all_valid_rules, all_invalid_rules, debug_logs

        chunk_batches = self._group_chunks_into_batches(chunks)
        total = len(chunk_batches)
        completed = 0

        if progress_callback is not None:
            progress_callback(0, total)

        indexed_results: List[Tuple[int, List[Rule], List[dict], Dict[str, Any]]] = []

        with ThreadPoolExecutor(max_workers=min(self.max_workers, total)) as executor:
            future_map = {
                executor.submit(self.extract_from_chunk_batch, batch): idx
                for idx, batch in enumerate(chunk_batches)
            }

            for future in as_completed(future_map):
                idx = future_map[future]
                valid_rules, invalid_rules, debug_info = future.result()
                indexed_results.append((idx, valid_rules, invalid_rules, debug_info))
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total)

        indexed_results.sort(key=lambda item: item[0])

        for _, valid_rules, invalid_rules, debug_info in indexed_results:
            all_valid_rules.extend(valid_rules)
            all_invalid_rules.extend(invalid_rules)
            debug_logs.append(debug_info)

        return all_valid_rules, all_invalid_rules, debug_logs


if __name__ == "__main__":
    sample_chunks = [
        PolicyChunk(
            source_clause="2.1",
            section_title="Section 2: Three Way Match",
            text="Invoice amount must match PO amount",
        ),
        PolicyChunk(
            source_clause="2.2(c)",
            section_title="Section 2: Three Way Match",
            text="Escalate if invoice exceeds PO by >= 10%",
        ),
        PolicyChunk(
            source_clause="Section 2: Three Way Match-B1",
            section_title="Section 2: Three Way Match",
            text="GSTIN must be valid",
        ),
        PolicyChunk(
            source_clause="Section 2: Three Way Match-B2",
            section_title="Section 2: Three Way Match",
            text="PAN must match GSTIN",
        ),
    ]

    extractor = RuleExtractor(use_mock=True)
    valid_rules, invalid_rules, debug_logs = extractor.extract_from_chunks(sample_chunks)

    print("\nVALID RULES:")
    for rule in valid_rules:
        print(rule.model_dump())

    print("\nINVALID RULES:")
    print(invalid_rules)

    print("\nDEBUG LOGS:")
    for item in debug_logs:
        print(item)
