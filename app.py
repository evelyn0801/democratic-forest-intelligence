"""Democratic Forest Futures — Interactive Governance & Scenario Prototype (Layer 6 / Artifact 4).

Launch locally or on a public institution server:
    streamlit run app.py

This application is intentionally framed as an *interactive governance and
scenario prototype* — NOT a technocratic "giant dashboard." AI provides
evidence, spatial predictions, 90% conformal uncertainty intervals, and
explicit computational cost tags; humans and communities provide the values,
constraints, and governance choices.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Ensure local src/dfi is importable when invoked via `streamlit run app.py`
REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dfi.config import COMPUTE_REGIONS, get_active_study
from dfi.governance import DEFAULT_REGIME_SPECS, regime_display_label
from dfi.prototype import (
    PARTICIPATORY_EVALUATION_ITEMS,
    REGIME_BY_ID,
    DeliberationSession,
    StakeholderPreferences,
    build_equity_livelihood_figure,
    build_pareto_context_figure,
    build_proposal_folium_map,
    build_tradeoff_profile_figure,
    build_uncertainty_npv_figure,
    discover_processed_studies,
    landscape_resource_ranges,
    load_study_bundle,
    summarize_participatory_evaluations,
)

st.set_page_config(
    page_title="Democratic Forest Futures — Governance & Scenario Prototype",
    page_icon="🌲",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading cached ecological, ML, and governance layers...")
def _load_bundle_cached(study_dir_str: str):
    return load_study_bundle(study_dir_str)


def _get_session(study_id: str, bundle) -> DeliberationSession:
    key = f"dfi_session_{study_id}"
    if key not in st.session_state:
        st.session_state[key] = DeliberationSession(bundle)
    return st.session_state[key]


def main() -> None:
    st.title("🌲 Democratic Forest Futures — Interactive Governance & Scenario Prototype")
    st.caption(
        "**AI as ecological instrument, not autonomous authority.** "
        "Adjust ecological priorities, governance institutions, resource limits, uncertainty aversion, "
        "and upstream jurisdictional guardrails to explore conditional restoration outcomes across all 6 system layers."
    )

    processed_root = REPO_ROOT / "data" / "processed"
    studies = discover_processed_studies(processed_root)
    if not studies:
        st.error(
            f"No processed study areas found under `{processed_root}`. "
            "Run Notebooks 00–06 first to generate cached spatial layers."
        )
        st.stop()

    with st.sidebar:
        st.header("1. Study Landscape")
        active = get_active_study(processed_root)
        study_id = st.selectbox(
            "Processed Study Area",
            studies,
            index=studies.index(active) if active in studies else 0,
            help="Defaults to the active study area chosen in Notebook 00 (preset or custom bbox).",
        )
        bundle = _load_bundle_cached(str(processed_root / study_id))
        session = _get_session(study_id, bundle)
        st.caption(f"{bundle.cfg.name} · {bundle.cfg.biome} · {len(bundle.candidates):,} candidates")

        st.header("2. Governance Institution (Layer 5)")
        regime_options = [s.regime_id for s in DEFAULT_REGIME_SPECS]
        regime_id = st.selectbox(
            "Governance Hypothesis",
            regime_options,
            index=5,
            format_func=lambda rid: regime_display_label(REGIME_BY_ID[rid]),
            help="Market and Regulated Market are profit-driven comparison regimes, not recommendations.",
        )
        strategy = st.radio(
            "Decision Rule",
            ["weighted_preferences", "minimax_balanced", "regime_default"],
            format_func=lambda k: {
                "weighted_preferences": "Stakeholder Priority Sliders",
                "minimax_balanced": "Balanced Minimax Parity (4D)",
                "regime_default": "Canonical Regime Baseline",
            }[k],
        )

        st.header("3. Ecological Priorities (Layer 2)")
        st.caption(
            "Starts from the conservation-first default: biodiversity 35%, connectivity 25%, "
            "resilience 25%, carbon 15%. Adjust as your group decides."
        )
        w_disabled = strategy == "regime_default"
        w_carbon = st.slider("Carbon Sequestration", 0.0, 1.0, 0.15, 0.05, disabled=w_disabled)
        w_bio = st.slider("Biodiversity Habitat", 0.0, 1.0, 0.35, 0.05, disabled=w_disabled)
        w_conn = st.slider("Corridor Connectivity (ΔPC)", 0.0, 1.0, 0.25, 0.05, disabled=w_disabled)
        w_res = st.slider("Hydrologic & Climate Resilience", 0.0, 1.0, 0.25, 0.05, disabled=w_disabled)
        res = landscape_resource_ranges(bundle)
        w_comm = 0.0
        if res["has_community_layer"]:
            w_comm = st.slider(
                "Community-Defined Priorities",
                0.0,
                1.0,
                0.0,
                0.05,
                disabled=strategy != "weighted_preferences",
                help="From the community-supplied priority layer attached for this study area.",
            )

        st.header("4. Resource Limits & Pricing (Layer 4)")
        # Caps and slider ranges scale to THIS landscape's eligible restorable area
        rb, ra, rl = (res["ranges"][k] for k in ("max_budget", "max_area_ha", "max_labor_days"))
        max_budget = st.number_input(
            "Budget Cap", rb["min"], rb["max"], res["defaults"]["max_budget"], rb["step"]
        )
        max_area = st.slider(
            "Land Area Cap (ha)", ra["min"], ra["max"], res["defaults"]["max_area_ha"], ra["step"]
        )
        max_labor = st.slider(
            "Labor Cap (person-days)", rl["min"], rl["max"], res["defaults"]["max_labor_days"], rl["step"]
        )
        carbon_price = st.slider("Carbon Price ($ / tCO2e)", 25.0, 200.0, 80.0, 5.0)
        extra_caps: dict[str, float] = {}
        for key, label in (("water_m3", "Water Cap (m³, 0 = none)"), ("seedlings", "Planting Stock Cap (seedlings, 0 = none)")):
            total = res["landscape_totals"].get(key, 0.0)
            if total > 0:
                cap = st.number_input(
                    label, 0.0, float(total), float(res["extra_caps"].get(key, 0.0)), max(1.0, round(total / 100.0))
                )
                if cap > 0:
                    extra_caps[key] = float(cap)

        st.header("5. Equity, UQ & Sovereignty Guardrails")
        min_deficit = st.slider("Canopy-Deficit Equity Floor", 0.0, 0.50, 0.25, 0.05)
        max_zone_share = st.slider("Max Area Share per Neighborhood Zone", 0.12, 1.0, 0.22, 0.02)
        cqr_conservative = st.checkbox(
            "Risk-Averse Mode (optimize on 90% CQR Lower Carbon Bound)", value=False
        )
        fpic_mask = st.checkbox(
            "Apply Upstream FPIC / Sovereignty Exclusion Boundary",
            value=False,
            help=(
                "Jurisdictional hard exclusion upstream of optimization (never a numeric slider weight). "
                "Uses cfg.sovereignty_mask_geojson if provided, or an explicitly labeled illustrative test."
            ),
        )
        grass_precaution = st.checkbox(
            "Strict Grassland Precaution (exclude >=50% grass units)", value=False
        )
        compute_region = st.selectbox(
            "Layer 3 Compute Electricity Grid",
            sorted(COMPUTE_REGIONS.keys()),
            index=sorted(COMPUTE_REGIONS.keys()).index(bundle.cfg.compute_region),
        )

        st.header("6. Bookmark for Deliberation")
        proposal_name = st.text_input("Proposal Label", value="Community Proposal")
        col_b1, col_b2 = st.columns(2)
        bookmark_clicked = col_b1.button("Bookmark", type="primary", width="stretch")
        clear_clicked = col_b2.button("Clear All", width="stretch")
        if clear_clicked:
            session.clear_proposals()

    prefs = StakeholderPreferences(
        proposal_name=proposal_name.strip() or "Community Proposal",
        regime_id=regime_id,
        optimization_strategy=strategy,
        w_carbon=w_carbon,
        w_biodiversity=w_bio,
        w_connectivity=w_conn,
        w_resilience=w_res,
        w_community=float(w_comm),
        extra_caps=extra_caps,
        max_budget=float(max_budget),
        max_area_ha=float(max_area),
        max_labor_days=float(max_labor),
        carbon_price_per_tco2e=float(carbon_price),
        min_canopy_deficit_share=float(min_deficit),
        max_zone_area_share=float(max_zone_share),
        use_cqr_conservative_carbon=cqr_conservative,
        apply_fpic_sovereignty_mask=fpic_mask,
        exclude_grassland_dominant_units=grass_precaution,
        compute_region=compute_region,
    )

    proposal = session.evaluate_and_record(prefs, bookmark=bookmark_clicked)
    r = proposal.result
    ct = proposal.compute_tag

    # Mandatory explicit framing banner
    st.info(f"**Explicit Assumptions & Conditional Outcomes:** {proposal.assumptions_statement}")

    # Top KPI summary strip across all 6 layers
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Selected Area", f"{r.total_area_ha:.1f} ha", f"{r.n_units_selected} units ({r.status})")
    k2.metric(
        "30-yr Carbon (Mid)",
        f"{r.carbon_tco2e_mid:,.0f} tCO₂e",
        f"90% CQR: [{r.carbon_tco2e_low:,.0f}, {r.carbon_tco2e_high:,.0f}]",
    )
    k3.metric("Min Ecological Floor", f"{r.min_ecological_pct:.1f}%", f"Mean 4D: {r.mean_ecological_pct:.1f}%")
    k4.metric("Spatial Gini / Deficit", f"{r.spatial_gini_share:.3f}", f"{r.canopy_deficit_area_share_pct:.1f}% low-canopy")
    k5.metric("Retained Local Wages", f"${r.locally_retained_income:,.0f}", f"{r.fte_job_years:.1f} FTE-yrs @ ${r.daily_wage:.0f}/d")
    k6.metric(
        "Layer 3 Compute Tag",
        f"{ct['solve_energy_wh'] * 1000:.2f} mWh",
        f"{ct['solve_sec']:.2f}s · {ct['solve_carbon_mg']:.3f} mg CO₂e",
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🗺️ Active Scenario & Spatial Map",
            "📊 Trade-Offs, Pareto & CQR Uncertainty",
            "🤝 Side-by-Side Deliberation & Briefing",
            "⚖️ Transparency: Compute, Sovereignty & OCAP®/CARE",
            "📝 Participatory Evaluation",
        ]
    )

    with tab1:
        col_m1, col_m2 = st.columns([1, 2])
        with col_m1:
            compare_id = st.selectbox(
                "Compare Spatial Footprint Against",
                [s.regime_id for s in DEFAULT_REGIME_SPECS],
                index=0,
                format_func=lambda rid: regime_display_label(REGIME_BY_ID[rid]),
            )
            st.markdown("#### Governance Institutional Profile")
            st.write(proposal.regime_spec.institutional_summary)
            st.markdown(f"- **Decision Authority:** {r.decision_authority}")
            st.markdown(f"- **Public vs. Private/Community Cost:** `${r.public_cost:,.0f}` / `${r.private_or_community_cost:,.0f}`")
            st.markdown(f"- **Market NPV (Mid / 90% CQR Low):** `${r.npv_market_mid:,.0f}` / `${r.npv_market_cqr_low:,.0f}`")
            st.markdown(f"- **AI Transparency:** {r.ai_transparency_standard}")
            if proposal.jaccard_vs_regimes:
                st.markdown("#### Spatial Jaccard Overlap vs. 6 Regimes")
                st.dataframe(
                    pd.DataFrame(
                        {"Regime": list(proposal.jaccard_vs_regimes.keys()), "Jaccard Overlap": list(proposal.jaccard_vs_regimes.values())}
                    ),
                    hide_index=True,
                    width="stretch",
                )
        with col_m2:
            fmap = build_proposal_folium_map(bundle, proposal, compare_regime_id=compare_id)
            map_html = fmap._repr_html_()
            if hasattr(st, "iframe"):
                st.iframe(map_html, height=560)
            else:
                components.html(map_html, height=560, scrolling=False)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                build_tradeoff_profile_figure(proposal, bundle.governance_df),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                build_pareto_context_figure(proposal, bundle.pareto_4d_df, bundle.scenarios_df),
                width="stretch",
            )
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                build_uncertainty_npv_figure(proposal, bundle.governance_df),
                width="stretch",
            )
        with c4:
            st.plotly_chart(
                build_equity_livelihood_figure(proposal, bundle.governance_df),
                width="stretch",
            )

    with tab3:
        st.markdown(
            "Bookmark multiple stakeholder proposals from the sidebar — or seed three illustrative "
            "community perspectives below — to compare ecological trade-offs, spatial overlap, "
            "and export a transparent deliberative briefing."
        )
        if st.button("Seed 3 Illustrative Stakeholder Perspectives"):
            examples = [
                StakeholderPreferences(
                    proposal_name="Private Carbon Investor",
                    regime_id="1_market_allocation",
                    optimization_strategy="regime_default",
                    carbon_price_per_tco2e=float(carbon_price),
                    max_budget=float(max_budget),
                    max_area_ha=float(max_area),
                    max_labor_days=float(max_labor),
                    compute_region=compute_region,
                ),
                StakeholderPreferences(
                    proposal_name="Watershed & Biodiversity Coalition",
                    regime_id="4_commons_governance",
                    optimization_strategy="weighted_preferences",
                    w_carbon=0.10,
                    w_biodiversity=0.35,
                    w_connectivity=0.35,
                    w_resilience=0.20,
                    min_canopy_deficit_share=0.15,
                    max_budget=float(max_budget),
                    max_area_ha=float(max_area),
                    max_labor_days=float(max_labor),
                    compute_region=compute_region,
                ),
                StakeholderPreferences(
                    proposal_name="Risk-Averse Participatory Assembly",
                    regime_id="6_participatory_democratic",
                    optimization_strategy="minimax_balanced",
                    min_canopy_deficit_share=0.30,
                    use_cqr_conservative_carbon=True,
                    apply_fpic_sovereignty_mask=True,
                    max_budget=float(max_budget),
                    max_area_ha=float(max_area),
                    max_labor_days=float(max_labor),
                    compute_region=compute_region,
                ),
            ]
            for ex in examples:
                session.evaluate_and_record(ex, bookmark=True)
            st.rerun()

        comp_tbl = session.comparison_table()
        if comp_tbl.empty:
            st.warning("No proposals bookmarked yet. Click **Bookmark** in the sidebar or seed the 3 example perspectives above.")
        else:
            st.dataframe(comp_tbl, hide_index=True, width="stretch")
            st.markdown("#### Proposal-vs-Proposal Spatial Jaccard Overlap")
            st.dataframe(session.proposal_jaccard_matrix(), width="stretch")

            d1, d2 = st.columns(2)
            d1.download_button(
                "Download Deliberation Briefing (.md)",
                data=session.export_briefing_markdown(),
                file_name=f"{bundle.cfg.id}_deliberation_briefing.md",
                mime="text/markdown",
                width="stretch",
            )
            d2.download_button(
                "Download Reproducible Record (.json)",
                data=session.export_briefing_json(),
                file_name=f"{bundle.cfg.id}_deliberation_record.json",
                mime="application/json",
                width="stretch",
            )

            st.markdown("#### Close the Loop: Send a Proposal Back to the Optimizer")
            st.caption(
                "A proposal the group chooses to carry forward becomes *new constraints* "
                "(resource caps, upstream exclusions, risk posture, objective weights) for "
                "Notebook 05 — not an automated decision. Re-run Notebook 05 with "
                "`APPLY_STAKEHOLDER_FEEDBACK = True` after saving."
            )
            fb_names = [p.prefs.proposal_name for p in session.proposals]
            fb_choice = st.selectbox("Proposal to carry forward", fb_names, index=len(fb_names) - 1)
            fb_payload = session.export_feedback_constraints(fb_choice)
            f1, f2 = st.columns(2)
            f1.download_button(
                "Download Feedback Constraints (.json)",
                data=json.dumps(fb_payload, indent=2),
                file_name=f"{bundle.cfg.id}_stakeholder_feedback.json",
                mime="application/json",
                width="stretch",
            )
            if f2.button("Save to Study Folder for Notebook 05", width="stretch"):
                saved = session.save_feedback_constraints(fb_choice)
                st.success(f"Saved {saved.name} to {saved.parent}")

    with tab4:
        st.markdown("### Layer 3 — Live Session AI & Optimization Compute Ledger")
        l_cols = st.columns(4)
        l_cols[0].metric("Upstream ML Model", session.ledger.upstream_model_name)
        l_cols[1].metric("Session Re-Optimizations", str(session.ledger.n_reoptimizations))
        l_cols[2].metric("Cumulative Energy", f"{session.ledger.cumulative_energy_wh * 1000:.2f} mWh")
        l_cols[3].metric(
            "Cumulative Water / CO₂e",
            f"{session.ledger.cumulative_water_ml:.3f} mL",
            f"{session.ledger.cumulative_carbon_mg:.3f} mg CO₂e ({compute_region})",
        )
        st.caption(
            "Upstream model cost tag source: "
            + (
                "measured in the Phase 4 Sustainable AI audit"
                if session.ledger.upstream_cost_source == "layer3_audit"
                else "documented fallback defaults (run Notebook 04 to measure this study area)"
            )
        )
        if session.ledger.history:
            st.dataframe(pd.DataFrame(session.ledger.history).tail(15), hide_index=True, width="stretch")

        st.markdown("### Non-Reductive Territorial Context & OCAP® / CARE Readiness Audit")
        st.warning(f"**Territorial Context:** {bundle.cfg.territorial_context}")
        st.dataframe(bundle.ocap_care_df, hide_index=True, width="stretch")


    with tab5:
        st.markdown("### Participatory Testing: Transparency & Technocratic-Bias Evaluation")
        st.caption(
            "Anonymous: no names or contact details are collected. Responses are appended to "
            "this study area's `participatory_evaluations.jsonl`. Research with human participants "
            "requires research-ethics-board approval before use."
        )
        with st.form("participatory_evaluation", clear_on_submit=True):
            role = st.text_input("Your role (self-described, e.g., resident, conservation authority)")
            answers = {
                item["id"]: st.slider(item["text"], 1, 5, 3, key=f"eval_{item['id']}")
                for item in PARTICIPATORY_EVALUATION_ITEMS
            }
            comments = st.text_area("What was missing, confusing, or misleading?")
            if st.form_submit_button("Submit Evaluation"):
                session.record_participant_evaluation(
                    answers, participant_role=role, comments=comments, proposal_name=prefs.proposal_name
                )
                st.success("Thank you — your evaluation was recorded.")
        summary_df = summarize_participatory_evaluations(session.load_participant_evaluations())
        if not summary_df.empty:
            st.markdown("#### Aggregated Responses (higher = better for democratic deliberation)")
            st.dataframe(summary_df, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
