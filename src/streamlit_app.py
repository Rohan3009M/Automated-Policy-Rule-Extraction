from __future__ import annotations

import json
import logging
import os
from typing import Any
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from chunker import chunk_policy, split_document_into_sections
from conflict_detector import detect_conflicts
from executor import execute_rules
from extractor import RuleExtractor


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
APP_LOG_PATH = OUTPUT_DIR / "streamlit_app.log"

logger = logging.getLogger("streamlit_app")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(APP_LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    )
    logger.addHandler(file_handler)
    logger.propagate = False

DEFAULT_INVOICE = {
    "invoice_total": 1120000,
    "po_total": 1000000,
    "vendor_gstin_valid": False,
    "pan_gstin_match": False,
    "vendor_watchlist": True,
}


def resolve_gemini_api_key() -> tuple[str | None, str]:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_key = os.getenv(name)
        if env_key:
            return env_key, f".env/environment ({name})"

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        secret_key = None

    if secret_key:
        return str(secret_key), "streamlit secrets"

    return None, "missing"


def build_pipeline_result(
    policy_text: str,
    invoice_payload: dict[str, Any],
    model: str,
    use_live_llm: bool,
    include_conflicts: bool,
    include_execution: bool,
    include_debug: bool,
    api_key: str | None,
    api_key_source: str,
    progress_callback: Any = None,
) -> dict[str, Any]:
    chunks = chunk_policy(policy_text)
    sections = split_document_into_sections(policy_text)
    extractor = RuleExtractor(
        model=model,
        use_mock=not use_live_llm,
        fallback_to_mock=True,
        api_key=api_key,
    )
    valid_rules, invalid_rules, debug_logs = extractor.extract_from_chunks(
        chunks,
        progress_callback=progress_callback,
    )
    conflicts = detect_conflicts(valid_rules) if include_conflicts else []
    execution_summary = (
        execute_rules(valid_rules, invoice_payload) if include_execution else None
    )
    fallback_used = any("mock_fallback_after_error" in log.get("mode", "") for log in debug_logs)
    fallback_errors = [
        str(log.get("mode", ""))
        for log in debug_logs
        if "mock_fallback_after_error" in str(log.get("mode", ""))
    ]
    live_modes = [str(log.get("mode", "")) for log in debug_logs if str(log.get("mode", "")).startswith("live_")]

    return {
        "sections": sections,
        "chunks": chunks,
        "valid_rules": valid_rules,
        "invalid_rules": invalid_rules,
        "debug_logs": debug_logs if include_debug else [],
        "conflicts": conflicts,
        "execution_summary": execution_summary,
        "include_conflicts": include_conflicts,
        "include_execution": include_execution,
        "include_debug": include_debug,
        "fallback_used": fallback_used,
        "fallback_errors": fallback_errors,
        "api_key_source": api_key_source,
        "live_modes": live_modes,
    }


def render_metrics(result: dict[str, Any]) -> None:
    execution_summary = result["execution_summary"]
    metric_cols = st.columns(4)
    metric_cols[0].metric("Chunks", len(result["chunks"]))
    metric_cols[1].metric("Valid Rules", len(result["valid_rules"]))
    metric_cols[2].metric("Invalid Rules", len(result["invalid_rules"]))
    metric_cols[3].metric("Conflicts", len(result["conflicts"]) if result["include_conflicts"] else "-")

    if result["include_execution"] and execution_summary is not None:
        st.caption(
            "Triggered actions: "
            + (", ".join(execution_summary.final_actions) if execution_summary.final_actions else "none")
        )


def render_rules_table(result: dict[str, Any]) -> None:
    rules_table = [
        {
            "rule_id": rule.rule_id,
            "category": rule.category,
            "action": rule.action,
            "priority": rule.priority,
            "confidence": rule.confidence,
            "source_clause": rule.source_clause,
            "description": rule.description,
        }
        for rule in result["valid_rules"]
    ]
    if rules_table:
        st.dataframe(rules_table, use_container_width=True)
    else:
        st.info("No valid rules were extracted.")


def render_execution(result: dict[str, Any]) -> None:
    execution_summary = result["execution_summary"]
    if execution_summary is None:
        st.info("Execution was not enabled for this run.")
        return

    st.subheader("Execution Summary")
    st.json(execution_summary.model_dump())

    if execution_summary.final_actions:
        st.caption("Triggered actions")
        st.write(", ".join(execution_summary.final_actions))
    else:
        st.caption("No actions were triggered for the supplied invoice payload.")


def main() -> None:
    st.set_page_config(
        page_title="Cashflo Policy Rule Extractor",
        page_icon="P",
        layout="wide",
    )

    st.title("Cashflo AP Policy Rule Extractor")
    st.write(
        "Upload or edit a policy document, extract structured executable rules, "
        "inspect validation and conflicts, and run them against a test invoice."
    )

    with st.sidebar:
        st.header("Settings")
        use_live_llm = st.checkbox("Try live Gemini", value=False)
        model = st.text_input("Gemini model", value="gemini-2.5-flash", disabled=not use_live_llm)
        include_conflicts = st.checkbox("Detect conflicts", value=False)
        include_execution = st.checkbox("Run invoice execution", value=False)
        include_debug = st.checkbox("Keep debug logs", value=False)
        st.caption("Deterministic local extraction is the default. Live Gemini is optional and falls back to local extraction on failure.")

        if include_execution:
            invoice_text = st.text_area(
                "Invoice JSON",
                value=json.dumps(DEFAULT_INVOICE, indent=2),
                height=220,
            )
        else:
            invoice_text = json.dumps(DEFAULT_INVOICE)

    left_col, right_col = st.columns([1.5, 0.8])

    with left_col:
        uploaded_file = st.file_uploader(
            "Upload a policy file",
            type=["txt", "md"],
            help="TXT and Markdown are supported directly.",
        )

        if uploaded_file is not None:
            st.session_state["policy_text"] = uploaded_file.read().decode("utf-8")

        if "policy_text" not in st.session_state:
            st.session_state["policy_text"] = ""

        policy_text = st.text_area(
            "Policy document",
            key="policy_text",
            height=480,
            placeholder="Paste policy text here or upload a file.",
        )

    with right_col:
        st.subheader("Run")
        st.caption("Paste a policy or upload a file, then extract rules.")

    if st.button("Extract Rules", type="primary", use_container_width=True):
        if not policy_text.strip():
            st.error("Policy text is required.")
            return

        api_key = None
        api_key_source = "local deterministic mode"
        if use_live_llm:
            api_key, api_key_source = resolve_gemini_api_key()
        if use_live_llm and not api_key:
            logger.error("Gemini API key missing while live extraction was requested.")
            st.info("Request could not be completed. A local log entry was created.")
            return

        invoice_payload = DEFAULT_INVOICE
        if include_execution:
            try:
                invoice_payload = json.loads(invoice_text)
            except json.JSONDecodeError as exc:
                logger.error("Invalid invoice JSON supplied: %s", exc)
                st.info("Request could not be completed. A local log entry was created.")
                return

        with st.spinner("Extracting rules..."):
            try:
                progress_bar = st.progress(0, text="Preparing extraction...")

                def update_progress(completed: int, total: int) -> None:
                    if total <= 0:
                        progress_bar.progress(0, text="Preparing extraction...")
                        return
                    percent = int((completed / total) * 100)
                    progress_bar.progress(
                        percent,
                        text=f"Processing {completed}/{total} clauses",
                    )

                st.session_state["pipeline_result"] = build_pipeline_result(
                    policy_text=policy_text,
                    invoice_payload=invoice_payload,
                    model=model,
                    use_live_llm=use_live_llm,
                    include_conflicts=include_conflicts,
                    include_execution=include_execution,
                    include_debug=include_debug,
                    api_key=api_key,
                    api_key_source=api_key_source,
                    progress_callback=update_progress,
                )
                progress_bar.progress(100, text="Extraction complete")
            except Exception as exc:
                logger.exception("Pipeline execution failed.")
                st.info("Request could not be completed. A local log entry was created.")
                return

    result = st.session_state.get("pipeline_result")
    if not result:
        return

    if not use_live_llm:
        st.caption("Extraction mode: local deterministic")
    else:
        st.caption(f"API key source: {result['api_key_source']}")
        if result["fallback_used"]:
            logger.warning(
                "Live Gemini extraction fell back to deterministic mode. Details: %s",
                " | ".join(result["fallback_errors"][:5]),
            )

    render_metrics(result)

    tab_summary, tab_rules = st.tabs(["Summary", "Rules"])

    with tab_summary:
        st.subheader("Pipeline Snapshot")
        st.json(
            {
                "sections": len(result["sections"]),
                "chunks": len(result["chunks"]),
                "valid_rules": len(result["valid_rules"]),
                "invalid_rules": len(result["invalid_rules"]),
                "conflicts": len(result["conflicts"]) if result["include_conflicts"] else None,
                "triggered_actions": (
                    result["execution_summary"].final_actions
                    if result["include_execution"] and result["execution_summary"] is not None
                    else None
                ),
            }
        )

    with tab_rules:
        st.subheader("Valid Rules")
        render_rules_table(result)
        if result["valid_rules"]:
            st.download_button(
                "Download rules.json",
                data=json.dumps(
                    [rule.model_dump() for rule in result["valid_rules"]],
                    indent=2,
                ),
                file_name="rules.json",
                mime="application/json",
            )

    with st.expander("More details", expanded=False):
        st.subheader("Chunks")
        st.dataframe(
            [chunk.model_dump() for chunk in result["chunks"]],
            use_container_width=True,
        )

        st.subheader("Invalid entries")
        if result["invalid_rules"]:
            st.json(result["invalid_rules"])
        else:
            st.caption("No invalid rule entries.")

        if result["include_conflicts"]:
            st.subheader("Conflicts")
            if result["conflicts"]:
                st.dataframe(
                    [conflict.model_dump() for conflict in result["conflicts"]],
                    use_container_width=True,
                )
            else:
                st.caption("No conflicts detected.")

        if result["include_execution"]:
            render_execution(result)

        if result["include_debug"]:
            st.subheader("Debug logs")
            st.json(result["debug_logs"])


if __name__ == "__main__":
    main()
