<!--
Purpose: Generate unseen scenario U3 (Electronics Bench Components Catalog CSV >= 80 rows + Lab Assembly Procedure Markdown) for calculator + csv_lookup evaluation without weather/date tools.
Inputs: None (self-contained specification).
Expected output schema: _GeneratedCsvLabScenario (brief, procedure_md, components_rows >= 85 items with numeric fields).
Known failure modes: Generating fewer than 80 CSV rows, missing numeric fields, referencing weather/calendar dates, or failing to require arithmetic across retrieved/CSV rows.
-->

Generate a realistic, rich synthetic corpus and brief for **Scenario U3: VoltCraft Bench Electronics Components & Prototype Assembly Lab**.

Requirements:
1. **`components_rows`**: Generate **at least 85 unique component rows** for `components_catalog.csv` across realistic electronics categories (`Resistors`, `Capacitors`, `Microcontrollers`, `Voltage Regulators`, `Connectors`, `Sensors`, `MOSFETs`, `Display Modules`) with exact columns:
   - `sku` (e.g. `RES-1001` .. sequential/unique, NO duplicate IDs)
   - `component_name` (distinct real part names)
   - `category`
   - `unit_price_usd` (positive float with 2 decimals, e.g. `1.45`)
   - `pack_size` (integer >= 1, e.g. `1`, `5`, `10`, `25`)
   - `stock_qty` (integer >= 0, include ~10-12 low-stock items where `stock_qty < reorder_point`)
   - `reorder_point` (integer >= 5)
   - `voltage_rating_v` (float, e.g. `3.3`, `5.0`, `16.0`, `50.0`)
   - `lead_time_days` (integer >= 1)
   - `bin_location` (e.g. `Rack-A1`, `Drawer-B4`, etc.)
2. **`procedure_md`**: One clear Markdown procedural document (`lab_assembly_procedure.md`, ~1,200-1,800 chars) detailing:
   - Bench ESD grounding checklist, solder reflow soak & peak temperature tolerances (in Celsius), incoming tolerance inspection rules (`1%` metal-film resistors, `10%` bulk caps), low-stock replenishment batch sizing rule (ordering enough packs to reach `reorder_point + 2 * pack_size` plus standard `6%` lab bench kitting buffer fee or `5%` bench calibration waste allowance — pure math formula so calculator tool is genuinely useful!), and kit bill-of-materials verification rules.
3. **`brief`**: A clear 2-4 sentence brief asking for a lab bench & procurement assistant covering component SKU/bin lookups, identifying low-stock parts below `reorder_point`, computing multi-SKU kit or replenishment order costs and pack counts (`unit_price_usd * qty`, replenishment gap math), ESD/reflow assembly procedures, AND **one deliberately unsupported topic**: **hazardous lithium waste courier haulage permit fees** (MUST NOT appear in CSV or Markdown). Ensure NOTHING in brief or docs touches weather or current-date lookups.
