from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import orjson
from rich import print

from chunker import chunk_policy, load_policy_file
from conflict_detector import detect_conflicts
from executor import execute_rules
from extractor import RuleExtractor


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

RAW_POLICY_PATH = DATA_DIR / "raw" / "Sample_AP_Policy_Document.md"


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, data: Any) -> None:
    path.write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))


def load_policy_text() -> str:
    if not RAW_POLICY_PATH.exists():
        raise FileNotFoundError(
            f"Policy file not found at: {RAW_POLICY_PATH}\n"
            f"Create the file and place your AP policy text there."
        )
    return load_policy_file(str(RAW_POLICY_PATH))


def build_sample_invoice() -> dict:
    """
    Sample invoice payload for executor demo.
    Adjust as needed.
    """
    return {
        "invoice_total": 1120000,
        "po_total": 1000000,
        "vendor_gstin_valid": False,
        "pan_gstin_match": False,
        "vendor_watchlist": True,
    }


def main() -> None:
    print("[bold cyan]Starting Problem A pipeline...[/bold cyan]")

    ensure_output_dir()

    # 1. Load policy
    policy_text = load_policy_text()
    print("[green]Loaded policy text[/green]")

    # 2. Chunk policy
    chunks = chunk_policy(policy_text)
    print(f"[green]Created {len(chunks)} chunks[/green]")

    save_json(
        OUTPUT_DIR / "chunks.json",
        [chunk.model_dump() for chunk in chunks],
    )

    # 3. Extract rules
    extractor = RuleExtractor(use_mock=True, fallback_to_mock=True)
    valid_rules, invalid_rules, debug_logs = extractor.extract_from_chunks(chunks)

    print(f"[green]Extracted {len(valid_rules)} valid rules[/green]")
    print(f"[yellow]Found {len(invalid_rules)} invalid rule entries[/yellow]")

    save_json(
        OUTPUT_DIR / "rules.json",
        [rule.model_dump() for rule in valid_rules],
    )
    save_json(
        OUTPUT_DIR / "invalid_rules.json",
        invalid_rules,
    )
    save_json(
        OUTPUT_DIR / "debug_logs.json",
        debug_logs,
    )

    # 4. Detect conflicts
    conflicts = detect_conflicts(valid_rules)
    print(f"[green]Detected {len(conflicts)} conflicts/overlaps[/green]")

    save_json(
        OUTPUT_DIR / "conflicts.json",
        [conflict.model_dump() for conflict in conflicts],
    )

    # 5. Execute rules on sample invoice
    sample_invoice = build_sample_invoice()
    execution_summary = execute_rules(valid_rules, sample_invoice)

    print("[green]Executed rules on sample invoice[/green]")

    save_json(
        OUTPUT_DIR / "execution_result.json",
        execution_summary.model_dump(),
    )

    # 6. Console summary
    print("\n[bold]Summary[/bold]")
    print(json.dumps(
        {
            "chunks": len(chunks),
            "valid_rules": len(valid_rules),
            "invalid_rules": len(invalid_rules),
            "conflicts": len(conflicts),
            "triggered_actions": execution_summary.final_actions,
        },
        indent=2,
    ))

    print("\n[bold green]Pipeline completed successfully.[/bold green]")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
