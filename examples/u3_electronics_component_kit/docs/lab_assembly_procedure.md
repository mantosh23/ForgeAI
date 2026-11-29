# VoltCraft Bench Electronics Assembly & Inventory Procedure

## 1. ESD Grounding Checklist
Prior to any component handling or assembly, ensure proper Electrostatic Discharge (ESD) precautions are observed:
*   **ESD Mat:** Verify mat is clean, undamaged, and properly grounded to the common point ground.
*   **Wrist Strap:** Ensure wrist strap is securely fastened to the operator's wrist and connected to the ESD mat's common point ground. Test continuity daily.
*   **Footwear/Heel Straps:** If working in an ESD-safe area, ensure ESD-safe footwear or heel straps are worn and tested.
*   **Tools:** All tools (soldering irons, tweezers, cutters) must be ESD-safe.
*   **Packaging:** Components must remain in ESD-safe packaging until ready for use.

## 2. Solder Reflow Profile Tolerances
For surface-mount device (SMD) assembly, adhere to the following reflow profile guidelines:
*   **Preheat/Soak Zone:** Maintain a temperature range of 150°C to 200°C for 60-120 seconds. This allows for even heating and solvent evaporation.
*   **Reflow Zone (Peak Temperature):** Achieve a peak temperature of 235°C to 245°C for 20-40 seconds above 217°C (liquidus). Exceeding 250°C or prolonged exposure can damage components.
*   **Cooling Zone:** Rapid cooling is preferred, typically a ramp-down rate of 2-4°C/second, to ensure fine grain structure in solder joints.

## 3. Incoming Component Inspection Rules
All incoming components must undergo a visual and tolerance inspection:
*   **Resistors:** Metal-film resistors must be verified to within 1% tolerance using a multimeter. Carbon-film resistors typically accept 5% tolerance.
*   **Capacitors:** Bulk electrolytic capacitors must be within 10% of their stated capacitance. Ceramic capacitors generally have tighter tolerances but should be visually inspected for damage.
*   **Visual Inspection:** Check for physical damage, correct labeling, and quantity against the packing slip.

## 4. Low-Stock Replenishment Batch Sizing
When a component's `stock_qty` falls below its `reorder_point`, a replenishment order must be placed. The order quantity should be calculated to reach `reorder_point + 2 * pack_size`. Additionally, a standard `6%` lab bench kitting buffer fee or `5%` bench calibration waste allowance (whichever is applicable for the component category) must be added to the total quantity. This buffer/allowance is applied to the *final calculated quantity* before determining the number of packs. The number of packs to order is then `ceil(total_quantity / pack_size)`.

## 5. Kit Bill-of-Materials (BOM) Verification
Before initiating any prototype assembly, the kit BOM must be thoroughly verified:
*   **Component Count:** Cross-reference each component SKU and required quantity against the physical inventory pulled for the kit.
*   **Specification Match:** Ensure that the voltage rating, tolerance, and other critical specifications of the pulled components match the BOM requirements.
*   **Visual Confirmation:** Visually confirm component type and orientation markings where applicable (e.g., polarized capacitors, IC pin 1).
*   **Documentation:** Any discrepancies must be immediately reported and resolved before proceeding with assembly.
