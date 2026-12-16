# Sustainable Forest AI: Physical Resource Accounting & EIE

This document describes the Layer 3 / Artifact 2 physical compute accounting methodology implemented in `src/dfi/footprint.py` and `notebooks/04_sustainable_forest_ai_audit.ipynb`.

## 1. Physical System Boundaries

Every model family evaluated on buffered spatial splits is audited across four physical resource flows with explicit `low / mid / high` uncertainty intervals:

1. **Facility Electricity ($E_{\text{total}}$, Wh):**
   $$E_{\text{total}} = \text{PUE} \cdot \left(P_{\text{CPU}} + P_{\text{RAM}} + P_{\text{GPU}}\right) \cdot \frac{t_{\text{wall}}}{3600}$$
   - On NVIDIA GPU runtimes (e.g., Google Colab T4/L4), `pynvml` reads live GPU wattage directly (`±10–15%` uncertainty).
   - On virtualized CPUs where hardware RAPL counters are blocked, active CPU wattage is modeled transparently from process CPU utilization (`psutil`) between idle and TDP power with explicit `0.7×–1.4×` uncertainty bounds.
2. **Operational Electricity Carbon ($C_{\text{op}}$, gCO₂e):** Facility kWh multiplied by regional grid carbon intensity (`low / mid / high` gCO₂e/kWh across 7 grid profiles from `CA-QC` hydro to `CLOUD-US-EAST` and `GLOBAL-AVG`).
3. **Cooling & Grid Water ($W_{\text{op}}$, mL):** Facility kWh multiplied by regional direct + indirect Water Usage Effectiveness (`WUE`, L/kWh, following Li et al. 2023).
4. **Amortized Embodied Hardware Carbon ($C_{\text{emb}}$, gCO₂e):** Server + GPU fabrication emissions amortized over a 4-year (35,040 h) hardware lifecycle weighted by VM host share (following Gupta et al. / Luccioni et al.).

## 2. Ecological Information Efficiency (EIE) & Pareto Dominance

- **Incremental Ecological Skill:** $\Delta\text{Skill}_{\text{RMSE}}(m) = \max\!\left(0,\; 1 - \frac{\text{RMSE}(m)}{\text{RMSE}(\text{DummyBaseline})}\right)$.
- **EIE:** $\text{EIE}_{\text{energy}}(m) = \Delta\text{Skill}_{\text{RMSE}}(m) / E_{\text{total}}(m)$ (analogously per gCO₂e and per mL water).
- **Pareto Frontier:** Models maximizing Buffered Spatial $R^2$ while minimizing facility energy $E_{\text{total}}$. Any model consuming more energy for equal or lower spatial accuracy is flagged strictly **Pareto-dominated**.
- **Constrained Model Selector:** Solves $\max_m R^2(m)$ subject to user-supplied planetary compute caps $E(m) \le E_{\max}$, $C(m) \le C_{\max}$, $W(m) \le W_{\max}$.
