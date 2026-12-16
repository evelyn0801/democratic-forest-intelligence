# Socioeconomic & Political-Economy Governance Simulator (Layers 4 & 5)

## 1. Epistemic Positioning: Regimes as Falsifiable Hypotheses

A core principle of **Democratic Forest Intelligence (`dfi`)** is that institutional
governance structures must be tested as **competing empirical hypotheses** rather
than assumed as predetermined ideological conclusions. Every regime in
`src/dfi/governance.py` operates on the **exact same spatial candidates**,
**exact same biophysical predictions and 90% CQR uncertainty bounds**, and
**exact same aggregate resource caps** ($C_{\max}, L_{\max}, \text{Labor}_{\max}$),
differing strictly through explicit, user-editable institutional rules.

## 2. Universal Socioeconomic & Equity Proxies

To keep `dfi` universally runnable on any forest landscape worldwide using only
open global data (while welcoming local cadastral/census GIS overrides),
`enrich_candidates_socioeconomic()` derives:

- **Urban / Settlement Proximity (`dist_to_urban_m`):** Metric distance from each
  candidate hexagon to the nearest built-up planning unit (`built_frac >= 0.15`,
  with graceful fallback for deeply rural landscapes).
- **1-km Neighborhood Canopy Deficit (`local_canopy_deficit`, `is_canopy_deficit_community`):**
  Operationalizes the 3-30-300 urban-forestry equity rule (`<30%` neighborhood tree
  cover within 2 km of settlements).
- **Need-Normalized Spatial Gini (`compute_spatial_gini`):** Evaluates distributional
  equity on each neighborhood zone's *restored share of eligible candidate area*
  ($a_z / A^{\text{elig}}_z$), preventing already-forested zones with tiny candidate
  footprints from being misclassified as inequitably underserved.
- **Structural Tenure Proxy (`tenure_proxy`):** Explicitly labeled remote-sensing
  proxy distinguishing protected-area buffers, peri-urban edges, and private
  agricultural/rural woodlots until real municipal/parcel cadastres are supplied.

## 3. Institutional Mechanics of the 6 Governance Regimes

| Regime | Discount Rate $r$ (30-yr PVF) | Wage / Cost Mechanics | Public Funding | Local Wage Retention | Binding Rules / Objective |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **1. Market Allocation** | 8.0% (0.375) | \$190/day, +15% MRV brokerage | 0% | 45% | NPV-positive sites only; maximizes private carbon NPV |
| **2. Regulated Capitalism** | 5.5% (0.485) | \$250/day, +18% MRV + reg | 30% | 58% | Binding riparian ($\ge 50\%$) & biodiversity ($\ge 55\%$) floors + living wage |
| **3. Public Infrastructure** | 2.0% (0.747) | \$280/day, +10% admin, +15% ag easement friction | 100% | 78% | Maximizes watershed resilience, biodiversity, connectivity & protected buffers |
| **4. Commons Governance** | 2.5% (0.698) | \$220/day, -15% cash via civic co-stewardship, +20% labor days | 55% | 82% | Community canopy access + biodiversity + connectivity + $\le 18\%$ zone dispersion cap |
| **5. Cooperative Governance** | 3.5% (0.613) | \$270/day worker-owner wage, +15% training/nursery labor | 40% | 88% | Balanced 4D ecology + living-wage locally retained livelihood multiplier |
| **6. Participatory Democratic Planning** | 2.0% (0.747) | \$265/day living wage, +5% deliberative process overhead | 75% | 84% | Exact Augmented Minimax Chebyshev 4D parity + $\ge 30\%$ canopy-deficit equity floor + $\le 20\%$ zone cap |

## 4. Non-Reductive Indigenous Sovereignty & OCAP®/CARE Guardrails

Indigenous sovereignty, treaty obligations, and land stewardship are **never**
modeled as an optimization weight or lumped inside an "anti-capitalist" category:

1. **Upstream Jurisdictional Boundary (`apply_sovereignty_consent_mask`):**
   Supplying a Nation-governed GeoJSON (`cfg.sovereignty_mask_geojson`) removes
   non-consented lands upstream of *all six* governance solvers. When no external
   GeoJSON is present, the pipeline offers an explicitly flagged **synthetic FPIC
   sensitivity test** (`is_illustrative_boundary=True`) strictly to measure how
   jurisdictional consent boundaries shift feasible allocations — never claiming
   to represent real territorial borders.
2. **OCAP® & CARE Data-Sovereignty Audit (`evaluate_ocap_care_readiness`):**
   Audits every run across all 4 First Nations **OCAP®** principles (Ownership,
   Control, Access, Possession) and all 4 **CARE** principles (Collective Benefit,
   Authority to Control, Responsibility, Ethics), surfacing concrete legal,
   technical, and community-governance prerequisites before real-world use.
