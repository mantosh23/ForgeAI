"""Generate the two distinct synthetic demonstration corpora for Phase 10."""

from __future__ import annotations

from pathlib import Path


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_multipage_pdf(pages: list[list[str]]) -> bytes:
    """Create a valid PDF 1.4 document with Helvetica text pages (extractable by pypdf)."""
    objects: list[bytes] = []

    # Object 1: Catalog, Object 2: Pages, Object 3: Font
    page_obj_nums = [4 + idx * 2 for idx in range(len(pages))]
    kids_ref = " ".join(f"{num} 0 R" for num in page_obj_nums)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {len(pages)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for idx, lines in enumerate(pages):
        page_num = 4 + idx * 2
        content_num = page_num + 1
        stream_lines = ["BT", "/F1 11 Tf", "54 750 Td", "15 TL"]
        for line_idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            if line_idx == 0:
                stream_lines.append(f"({escaped}) Tj")
            else:
                stream_lines.append(f"T* ({escaped}) Tj")
        stream_lines.append("ET")
        stream_bytes = ("\n".join(stream_lines) + "\n").encode("latin-1", errors="replace")

        objects.append(
            (
                f"{page_num} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>\n"
                f"endobj\n"
            ).encode("ascii")
        )
        objects.append(
            f"{content_num} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_offset = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def build_demo_datasets(base_dir: Path | str = Path("examples")) -> tuple[Path, Path]:
    """Write `demo_1_workplace_policy` and `demo_2_maritime_ops` under `base_dir`."""
    root = Path(base_dir)

    # ---- Demo 1: Workplace & Benefits Policy (PDF + Markdown + TXT, no CSV) ----
    d1 = root / "demo_1_workplace_policy"
    d1_docs = d1 / "docs"
    d1_docs.mkdir(parents=True, exist_ok=True)
    (d1 / "brief.txt").write_text(
        (
            "Build a grounded workplace and benefits assistant for Northstar Systems employees "
            "covering paid time off (PTO) accrual and rollover caps, sick and bereavement leave, "
            "parental leave entitlements, home office and broadband stipends, travel expense ceilings, "
            "onboarding InfoSec SLAs, employee stock option vesting schedules, and on-site daycare "
            "tuition discounts."
        ),
        encoding="utf-8",
    )

    pdf_pages = [
        [
            "Northstar Systems Benefits Overview - Page 1: Paid Time Off and Leave",
            "Annual Paid Time Off (PTO) Accrual:",
            "- Full-time employees with 0 to 3 years of tenure accrue 18 PTO days per calendar year.",
            "- Full-time employees with 4 or more years of tenure accrue 24 PTO days per calendar year.",
            "- PTO Rollover Cap: employees with 0 to 3 years may carry over at most 5 unused days;",
            "  employees with 4+ years may carry over at most 8 unused days into the next year.",
            "- Carried-over PTO days expire if unused by March 31 of the following calendar year.",
            "Sick Leave and Bereavement:",
            "- Employees receive 10 paid sick leave days on January 1; unused sick days do not roll over.",
            "- Paid bereavement leave is granted for up to 5 business days for immediate family members.",
        ],
        [
            "Northstar Systems Benefits Overview - Page 2: Parental Leave and Wellness",
            "Parental Leave Entitlements:",
            "- Primary caregivers receive 16 weeks of 100% paid parental leave within 12 months of birth or adoption.",
            "- Secondary caregivers receive 8 weeks of 100% paid parental leave within 12 months of birth or adoption.",
            "Annual Wellness Stipend:",
            "- Eligible staff may claim up to $600 USD per calendar year for fitness memberships or wellness gear.",
            "- Wellness reimbursement receipts must be uploaded within 45 calendar days of purchase.",
        ],
    ]
    (d1_docs / "benefits_overview.pdf").write_bytes(_build_multipage_pdf(pdf_pages))

    (d1_docs / "remote_and_expenses.md").write_text(
        (
            "# Remote Work Stipends & Travel Expenses\n\n"
            "## Home Office & Internet Stipends\n"
            "- New full-time employees receive a one-time **$1,200 USD** home office setup stipend during their first 90 days.\n"
            "- Returning remote staff receive a **$300 USD** ergonomic refresh budget every 24 months.\n"
            "- Any single equipment item priced above **$400 USD** requires written manager pre-approval.\n"
            "- Monthly home broadband internet reimbursement is capped at **$75 USD per month** and requires an itemized bill submitted by the 10th day of the following month.\n\n"
            "## Business Travel & Meal Reimbursements\n"
            "- Meal per-diem limits: up to **$65 USD per day** for domestic travel and **$90 USD per day** for international travel (alcoholic beverages are excluded).\n"
            "- Lodging ceilings: **$260 USD per night** in Tier-1 metro cities and **$185 USD per night** in standard locations.\n"
            "- Expense claims must be submitted within **30 calendar days** of trip completion; submissions after 30 days require VP of Finance sign-off.\n"
        ),
        encoding="utf-8",
    )

    (d1_docs / "onboarding_security.txt").write_text(
        (
            "Northstar Systems Onboarding Information Security Standard\n\n"
            "Endpoint Security:\n"
            "- All issued laptops enforce AES-256 full-disk encryption and automatic screen lock after 5 minutes of inactivity.\n"
            "- Hardware MFA security keys must be registered on Day 1 before accessing source repositories.\n\n"
            "Incident Reporting & Offboarding SLAs:\n"
            "- Suspected phishing emails, compromised passwords, or lost facility badges must be reported to InfoSec within 1 hour.\n"
            "- Upon employee departure or role transfer, production API tokens and SSO sessions are revoked within 30 minutes of ticket filing.\n"
        ),
        encoding="utf-8",
    )

    # ---- Demo 2: Maritime Fleet Maintenance & Spares Ops (CSV + Markdown + TXT) ----
    d2 = root / "demo_2_maritime_ops"
    d2_docs = d2 / "docs"
    d2_docs.mkdir(parents=True, exist_ok=True)
    (d2 / "brief.txt").write_text(
        (
            "Build an operational and spare-parts assistant for BlueWave Marine fleet engineers and port "
            "coordinators covering spare parts inventory lookups, identifying low-stock parts below reorder "
            "thresholds, calculating spare replacement order costs, propulsion maintenance torque/pressure "
            "specifications, requisition approval limits, cold-weather fuel additives, crew payroll overtime "
            "tax withholding rules, and satellite internet crew billing plans."
        ),
        encoding="utf-8",
    )

    (d2_docs / "inventory_spares.csv").write_text(
        (
            "part_id,part_name,vessel_class,unit_price_usd,stock_qty,reorder_threshold,warehouse_port\n"
            "SP-101,Turbocharger Cartridge Assembly,Coastal-Class,4250.00,4,3,Rotterdam\n"
            "SP-102,Seawater Cooling Pump Seal Kit,Coastal-Class,340.00,2,6,Rotterdam\n"
            "SP-103,Main Alternator Bearing Set,Ocean-Freighter,1890.00,8,4,Singapore\n"
            "SP-104,High-Pressure Fuel Injector,Ocean-Freighter,780.00,3,8,Singapore\n"
            "SP-105,Bow Thruster Hydraulic Valve,Harbor-Tug,1150.00,5,3,Busan\n"
            "SP-106,Auxiliary Bilge Float Switch,Harbor-Tug,145.00,14,5,Busan\n"
            "SP-107,Exhaust Gas Temp Sensor Array,Ocean-Freighter,620.00,1,4,Hamburg\n"
            "SP-108,Stern Tube Aft Lip Seal,Coastal-Class,2750.00,3,2,Hamburg\n"
            "SP-109,Freshwater Plate Heat Exchanger Gasket,Coastal-Class,490.00,9,4,Rotterdam\n"
            "SP-110,Lubricating Oil Filter Element 10pk,Harbor-Tug,210.00,22,10,Busan\n"
            "SP-111,Emergency Steering Solenoid Pack,Ocean-Freighter,1420.00,2,5,Singapore\n"
            "SP-112,Rudder Stock Carrier Bearing,Harbor-Tug,3100.00,3,2,Hamburg\n"
        ),
        encoding="utf-8",
    )

    (d2_docs / "maintenance_procedures.md").write_text(
        (
            "# BlueWave Marine Fleet Maintenance Procedures\n\n"
            "## Propulsion & Engine Servicing\n"
            "- Perform main propulsion crankcase inspections every **500 running hours**.\n"
            "- Cylinder head mounting bolts must be torqued wet to **420 Nm (+/- 10 Nm)** in cross-star sequence.\n"
            "- Scheduled dry-dock hull coating and rudder clearance inspections occur every **30 months**.\n\n"
            "## Critical Component Checks\n"
            "- Seawater cooling pump mechanical seals (`SP-102`) must pass a **6.5 bar** hydrostatic pressure test prior to sail clearance.\n"
            "- Emergency steering solenoid packs (`SP-111`) undergo dual-redundancy bench verification every **90 days**.\n"
            "- High-pressure fuel injectors (`SP-104`) must be replaced in matched bank sets whenever cylinder exhaust delta exceeds **45 degrees Celsius**.\n"
        ),
        encoding="utf-8",
    )

    (d2_docs / "port_operations_notes.txt").write_text(
        (
            "BlueWave Marine Port Logistics and Requisition Rules\n\n"
            "Spares Requisition Approval Tiers:\n"
            "- Orders up to $5,000 USD total may be approved directly by the Port Coordinator.\n"
            "- Orders from $5,001 USD to $25,000 USD require Chief Engineer written sign-off.\n"
            "- Orders exceeding $25,000 USD require Fleet Operations Director authorization.\n\n"
            "Cold-Weather Operations & Emergency Dispatch:\n"
            "- Treat marine diesel tanks with a 2.5% winter flow improver additive by volume whenever port forecast ambient temperature drops below -5 degrees Celsius.\n"
            "- Critical spare requisitions (where warehouse stock_qty is below reorder_threshold) trigger Priority Courier Launch dispatch within 4 hours of approval at Rotterdam, Singapore, Busan, and Hamburg.\n"
        ),
        encoding="utf-8",
    )

    return d1, d2


if __name__ == "__main__":
    p1, p2 = build_demo_datasets()
    print(f"Built Demo 1 at: {p1.resolve()}")
    print(f"Built Demo 2 at: {p2.resolve()}")
