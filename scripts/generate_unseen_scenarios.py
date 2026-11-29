"""Generate the three Phase 15 unseen rehearsal scenarios via committed synthetic_docs prompts."""

from __future__ import annotations

import csv
import re
import textwrap
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient
from scripts.build_demo_datasets import _build_multipage_pdf

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "forgeai" / "prompts" / "synthetic_docs"
EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _load_synthetic_prompt(filename: str) -> str:
    raw = (PROMPTS_DIR / filename).read_text(encoding="utf-8")
    return re.sub(r"^\s*<!--.*?-->\s*", "", raw, count=1, flags=re.DOTALL).strip()


class _TextDocItem(BaseModel):
    filename: str
    content: str


class _GeneratedTextScenario(BaseModel):
    brief: str
    docs: list[_TextDocItem]


class _GeneratedMessyScenario(BaseModel):
    brief: str
    pdf_filename: str = Field(default="fare_and_pass_guide.pdf")
    pdf_pages: list[list[str]]
    kiosk_notes_filename: str = Field(default="station_kiosk_notes.txt")
    kiosk_notes_content: str
    addendum_filename: str = Field(default="refund_and_dispute_addendum.md")
    addendum_content: str


class _ComponentRow(BaseModel):
    sku: str
    component_name: str
    category: str
    unit_price_usd: float
    pack_size: int
    stock_qty: int
    reorder_point: int
    voltage_rating_v: float
    lead_time_days: int
    bin_location: str


class _GeneratedCsvLabScenario(BaseModel):
    brief: str
    procedure_filename: str = Field(default="lab_assembly_procedure.md")
    procedure_md: str
    components_rows: list[_ComponentRow]


class _ExtraComponentRows(BaseModel):
    components_rows: list[_ComponentRow]


def generate_unseen_scenarios(
    base_dir: Path | str = EXAMPLES_DIR,
    *,
    llm_client: LLMClient | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Invoke Gemini generator using committed prompts to materialize U1, U2, U3 scenarios."""
    root = Path(base_dir)
    if llm_client is None:
        cfg = ForgeConfig.from_env(
            require_api_key=True, max_llm_calls=30, timeout_seconds=120.0
        )
        client = LLMClient(config=cfg)
    else:
        client = llm_client

    # ---- U1: Short plain-text-only IT helpdesk SOPs ----
    u1_dir = root / "u1_it_helpdesk_sop"
    u1_docs = u1_dir / "docs"
    if force or not (u1_dir / "brief.txt").is_file():
        u1_prompt = _load_synthetic_prompt("u1_it_helpdesk_sop.md")
        u1_data = client.generate_structured(
            u1_prompt, _GeneratedTextScenario, role="generator", temperature=0.2
        )
        u1_docs.mkdir(parents=True, exist_ok=True)
        (u1_dir / "brief.txt").write_text(u1_data.brief.strip() + "\n", encoding="utf-8")
        for doc in u1_data.docs[:3]:
            fname = Path(doc.filename).name
            if not fname.endswith(".txt"):
                fname = f"{Path(fname).stem}.txt"
            (u1_docs / fname).write_text(doc.content.strip() + "\n", encoding="utf-8")

    # ---- U2: Messy regional metro PDF (tabular) + inconsistent MD/TXT + conflicting rule ----
    u2_dir = root / "u2_civic_transit_rules"
    u2_docs = u2_dir / "docs"
    if force or not (u2_dir / "brief.txt").is_file():
        u2_prompt = _load_synthetic_prompt("u2_civic_transit_rules.md")
        u2_data = client.generate_structured(
            u2_prompt, _GeneratedMessyScenario, role="generator", temperature=0.2
        )
        u2_docs.mkdir(parents=True, exist_ok=True)
        (u2_dir / "brief.txt").write_text(u2_data.brief.strip() + "\n", encoding="utf-8")
        pdf_name = Path(u2_data.pdf_filename).name
        if not pdf_name.endswith(".pdf"):
            pdf_name = "fare_and_pass_guide.pdf"
        wrapped_pages: list[list[str]] = []
        for page in u2_data.pdf_pages:
            out_lines: list[str] = []
            for raw_line in page:
                s = raw_line.rstrip()
                if "|" in s or len(s) <= 84:
                    out_lines.append(s)
                else:
                    out_lines.extend(textwrap.wrap(s, width=84) or [s])
            wrapped_pages.append(out_lines)
        (u2_docs / pdf_name).write_bytes(_build_multipage_pdf(wrapped_pages))
        kiosk_name = Path(u2_data.kiosk_notes_filename).name
        (u2_docs / kiosk_name).write_text(
            u2_data.kiosk_notes_content.strip() + "\n", encoding="utf-8"
        )
        addendum_name = Path(u2_data.addendum_filename).name
        (u2_docs / addendum_name).write_text(
            u2_data.addendum_content.strip() + "\n", encoding="utf-8"
        )

    # ---- U3: CSV-heavy electronics catalog (>=85 rows) + procedural assembly guide ----
    u3_dir = root / "u3_electronics_component_kit"
    u3_docs = u3_dir / "docs"
    u3_prompt = _load_synthetic_prompt("u3_electronics_component_kit.md")
    u3_data = client.generate_structured(
        (
            f"{u3_prompt}\n\nNote: For this first response, include `brief`, `procedure_md`, and "
            "the first 30 component rows (`CMP-1001`..`CMP-1030`) so responses stay compact."
        ),
        _GeneratedCsvLabScenario,
        role="generator",
        temperature=0.2,
    )
    all_raw_rows = list(u3_data.components_rows)
    while len(all_raw_rows) < 88:
        need = min(30, 90 - len(all_raw_rows))
        last_sku = all_raw_rows[-1].sku if all_raw_rows else "CMP-1030"
        topup = client.generate_structured(
            (
                f"{u3_prompt}\n\nGenerate {need} MORE unique electronics component rows continuing cleanly after `{last_sku}` "
                f"(using sequential SKUs matching prefixes RES-/CAP-/MCU-/REG-/CON-/SEN-/MOS-/DSP-). "
                "Include varied unit prices, pack sizes, stock quantities (several with stock_qty < reorder_point), "
                "voltage ratings, lead times, and bin locations. Do not repeat earlier SKUs or names."
            ),
            _ExtraComponentRows,
            role="generator",
            temperature=0.3,
        )
        if not topup.components_rows:
            break
        all_raw_rows.extend(topup.components_rows)

    u3_docs.mkdir(parents=True, exist_ok=True)
    (u3_dir / "brief.txt").write_text(u3_data.brief.strip() + "\n", encoding="utf-8")
    proc_name = Path(u3_data.procedure_filename).name
    (u3_docs / proc_name).write_text(u3_data.procedure_md.strip() + "\n", encoding="utf-8")

    # Deduplicate SKU rows deterministically while ensuring positive numeric values
    seen_skus: set[str] = set()
    clean_rows: list[dict[str, Any]] = []
    for row in all_raw_rows:
        sku = row.sku.strip()
        if not sku or sku in seen_skus:
            sku = f"CMP-{1001 + len(clean_rows):04d}"
        seen_skus.add(sku)
        clean_rows.append(
            {
                "sku": sku,
                "component_name": row.component_name.strip(),
                "category": row.category.strip(),
                "unit_price_usd": f"{max(0.05, float(row.unit_price_usd)):.2f}",
                "pack_size": max(1, int(row.pack_size)),
                "stock_qty": max(0, int(row.stock_qty)),
                "reorder_point": max(1, int(row.reorder_point)),
                "voltage_rating_v": f"{max(1.2, float(row.voltage_rating_v)):.1f}",
                "lead_time_days": max(1, int(row.lead_time_days)),
                "bin_location": row.bin_location.strip(),
            }
        )

    assert len(clean_rows) >= 85, f"Expected >= 85 CSV rows for U3, got {len(clean_rows)}"
    csv_path = u3_docs / "components_catalog.csv"
    fieldnames = list(clean_rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(clean_rows)

    return {"u1": u1_dir, "u2": u2_dir, "u3": u3_dir}


if __name__ == "__main__":
    out = generate_unseen_scenarios()
    for k, v in out.items():
        print(f"Generated {k}: {v}")
