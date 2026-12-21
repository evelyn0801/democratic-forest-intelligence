# Democratic Forest Futures — Interactive Prototype Guide (Layer 6 / Artifact 4)

## 1. Purpose & Framing Guardrail

The **Democratic Forest Futures** prototype merges all six operational layers
of `dfi` into a single, open-source deliberation environment designed for
municipalities, conservation authorities, community workshops, Indigenous
co-governance discussions, and thesis defense.

It is explicitly framed as an **interactive governance and scenario prototype**
— **not** a technocratic "giant dashboard":
- AI provides evidence, spatial predictions, 90% CQR uncertainty intervals, and
  explicit computational resource cost tags.
- Humans and communities provide values, priorities, equity floors, risk
  tolerance, and jurisdictional consent boundaries.
- Every output carries a dynamically generated assumptions banner:
  *"Under these explicit assumptions, this strategy produces these predicted
  outcomes — NOT a technocratic mandate."*

## 2. Architecture: Shared Engine, Dual Interfaces

All deliberation logic lives in [`src/dfi/prototype.py`](../src/dfi/prototype.py),
keeping analytics, MILP re-optimization, Layer 3 compute accounting, Plotly
visualizations, and Folium mapping 100% decoupled from the UI layer:

1. **Public Google Colab Interface (`notebooks/07_democratic_forest_futures_prototype.ipynb`):**
   - Zero local setup required; installs pinned dependencies (`plotly`, `ipywidgets`,
     `folium`, `geopandas`, `scipy`) in Cell 1.
   - Features a live `ipywidgets` deliberation workbench plus a deterministic
     4-stakeholder comparison that runs cleanly top-to-bottom.
2. **Standalone Public Web Application (`app.py`):**
   - Built on Streamlit for community workshops, public institutions, and thesis
     defense without exposing raw Python code to workshop participants.
   - Launch locally or on a server with:
     ```bash
     source .venv/bin/activate
     pip install -e ".[prototype]"
     streamlit run app.py
     ```

## 3. The Closed Feedback Loop

```
Layer 1 (Ecological Data & Hard Guardrails)
   ↓
Layer 2 (LightGBM + 90% CQR Intervals + ΔPC Connectivity)  ←── Layer 3 (Live Compute Cost Tag)
   ↓
Layer 4 & 5 (Socioeconomics + 6 Governance Institutions + Upstream FPIC Boundary)
   ↓
Layer 6 (Stakeholder Priorities, Risk Aversion & Equity Floors)
   ↓  [Sub-second HiGHS MILP reoptimize_from_stakeholder_preferences()]
Updated Spatial Diff Map + 4D Trade-Offs + Assumptions Statement + Briefing Export (.md / .json)
   ↓  [Export a carried-forward proposal: stakeholder_feedback.json]
Layer 2 & 4 re-run (Notebook 05 · apply_stakeholder_feedback): new constraints → recomputed scenarios
```

Key closed-loop levers available to stakeholders:
- **Priority Sliders or Minimax Parity:** Weight Carbon, Biodiversity,
  Connectivity, and Resilience directly, or enforce exact 4D Augmented Minimax
  Chebyshev parity.
- **Uncertainty-Aware Risk Aversion (`use_cqr_conservative_carbon`):** Switch
  the optimizer from median carbon predictions to Phase 2's calibrated **90% CQR
  lower carbon bound** to see how risk aversion reshapes restoration siting.
- **Upstream FPIC Jurisdictional Boundary (`apply_fpic_sovereignty_mask`):**
  Hard-excludes non-consented units upstream of optimization (using
  `cfg.sovereignty_mask_geojson` when provided, or an explicitly flagged
  illustrative sensitivity test).
- **Live Layer 3 Session Compute Ledger:** Measures exact wall-clock solve time,
  energy (mWh), cooling water (mL), and grid carbon (mg CO₂e) for every click,
  comparing cumulative interactive deliberation compute against a single heavy
  `PyTorchPatchCNN` pass.
- **Feedback Export (closing the loop):** `DeliberationSession.export_feedback_constraints()`
  / `save_feedback_constraints()` (or the *Close the Loop* panel in `app.py`) turn a
  proposal the group chooses to carry forward into constraints that Notebook 05 re-ingests.
  The model recomputes consequences; it never chooses on the group's behalf.
- **Deliberation Session & Briefing Export:** Bookmark multiple competing
  stakeholder proposals, inspect their spatial Jaccard overlap, and download a
  reproducible Markdown briefing and JSON audit record.

## 4. Participatory Testing (Phase VI)

The *Participatory Evaluation* tab (and `DeliberationSession.record_participant_evaluation`)
collects anonymous 1–5 Likert responses on eight items — transparency of assumptions,
understanding of uncertainty, clarity of trade-offs, ability to express community values,
perceived authority of the tool, hidden values, understanding of compute costs, and trust to
*inform* (not make) decisions. Items that signal technocratic bias are reverse-scored by
`summarize_participatory_evaluations`, so higher is always better for democratic deliberation.
No names or contact details are stored. Obtain research-ethics-board approval before testing
with community stakeholders.
