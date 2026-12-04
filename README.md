# ⚡ GridPulse-X: Autonomous Multi-Source Urban Microgrid & Emergency Mobility Orchestrator

[![Live Interactive Twin](https://img.shields.io/badge/Live%20Demo-Digital%20Twin%20Cockpit-22d3ee?style=for-the-badge)](https://zhouhongbao-cpu.github.io/gridpulse-x/)
[![Core SAMI](https://img.shields.io/badge/Core%20SAMI-1.6387x%20Super--Additive-34d399?style=for-the-badge)](#empirical-4-arm-ablation-proof)
[![Privacy Audit](https://img.shields.io/badge/Privacy-100%25%20PII%20Removed%20%7C%20%CE%B5%3D2.0-38bdf8?style=for-the-badge)](#trusted-data-space--privacy-architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

> **Proving `1 + 1 + 1 > 3` in Urban Resilience:** GridPulse-X is an end-to-end autonomous multi-source orchestration platform that fuses **urban meteorology**, **road traffic & mobility**, and **microgrid / EV charging / 5G base-station telemetry** inside a privacy-preserving Trusted Data Space to jointly prevent substation blackouts and slash emergency commute delays during extreme heatwaves, cloudburst floods, and compound climate disasters.

🚀 **Try the Live Interactive Digital Twin (Zero Install):** **[https://zhouhongbao-cpu.github.io/gridpulse-x/](https://zhouhongbao-cpu.github.io/gridpulse-x/)**

![GridPulse-X Empirical Super-Additive Multiplier Proof](assets/gridpulse_x_sami_overview.png)

---

## 🎯 Why Siloed City Systems Fail Under Extreme Weather

When a 40°C+ heatwave collides with rush-hour congestion, or a 75 mm/h cloudburst collapses solar PV output by 73.8% while flooding arterials and triggering panic EV fast-charging:
- **Energy utilities** react too late without weather or flood-induced charging queue visibility.
- **Traffic centers** route emergency vehicles blindly without knowing which substations or EV transit hubs are near overload.
- **5G & EV operators** sit on untapped flexible demand (tidal base-station sleep, V2G discharge, cross-zone EV load shifting) with no cross-domain coordination.

**GridPulse-X breaks these data silos autonomously** via a four-engine closed-loop orchestration pipeline:
1. **Privacy Sanitization Gatekeeper (`governance/src/privacy_sanitizer.py`)**: Enforces 256-bit cryptographically salted HMAC-SHA256 direct PII eradication (0 leaks), spatiotemporal `k`-anonymity (`k=11 ≥ 5`) & `l`-diversity (`l=4 ≥ 3`), calibrated Laplace Differential Privacy (`ε=2.0`, `96.88%` utility retention), and physics post-processing energy balance (`0.0 MW` error).
2. **Identical-Capacity Cross-Source Spatiotemporal Forecaster (`fusion_core/models/spatiotemporal_fusion.py`)**: Strictly uniform `HistGradientBoostingRegressor` architecture across all 4 ablation arms (eliminating model-capacity confounding), capturing 6-zone adjacency spillovers and third-order `Weather × Mobility × Energy` nonlinearities.
3. **Zero-Bias Multi-Zone Rolling Convex MPC Orchestrator (`fusion_core/models/coupled_dispatch_optimizer.py`)**: Solves 6-hour look-ahead linear programs via SciPy HiGHS across 6 functional zones (`Z01–Z06`, 9 authoritative corridors), coordinating BESS pre-charging, 2.4h daily-capped V2G reverse discharge, 5G tidal peak shaving, cross-zone EV charging redirection, VPP HVAC flexibility, and Tier-1 hospital lifeline protection (`Z06`). All 4 arms are settled by the **exact same ground-truth physics plant** with zero arm-identity flags.
4. **Live Interactive Digital Twin Command SaaS (`index.html`, `app.js`, `styles.css`)**: Zero-dependency deep-space command cockpit with 4-scenario playback, split-screen `Exp1 Silo vs Exp4 Tri-Fusion` live telemetry, 9-corridor particle animation, zone 48h deep-dive modals, and Privacy Audit inspection.

---

## 📊 Empirical 4-Arm Ablation Proof (`results/multiplier_ablation.json`)

Every number below is produced deterministically by `python fusion_core/run_ablation_experiments.py` (verified bit-identical SHA256 across `PYTHONHASHSEED=1` and `PYTHONHASHSEED=999` on out-of-sample evaluation):

| Evaluation Metric | Exp1 Energy Silo | Exp2 Energy + Weather | Exp3 Energy + Mobility | **Exp4 GridPulse-X (Tri-Fusion)** | Gain vs Exp1 | **SAMI (`>1.0` = Super-Additive)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Extreme Weather Forecast MAE (MW)** | 3.678 | 3.517 (-4.38%) | 3.394 (-7.72%) | **3.032** | **-17.58%** | **1.4529×** (+5.48 pp synergy) |
| **Extreme Peak Net Load (MW)** | 821.20 | 765.77 (-6.75%) | 796.61 (-2.99%) | **638.19** | **-22.29%** | **2.2885×** (+12.55 pp synergy) |
| **Emergency Commute ETA (min)** | 24.18 | 22.31 (-7.73%) | 21.76 (-10.01%) | **19.14** | **-20.84%** | **1.1747×** (+3.10 pp synergy) |
| **Substation Overloads (zone-hrs)** | 630 | 438 (-30.48%) | 491 (-22.06%) | **173** *(Z06 Med: 86→7)* | **-72.54%** *(Z06 -91.86%)* | **1.3807×** |
| **EV Fast-Charge Queue Wait (min)** | 9.04 | 8.69 (-3.87%) | 8.50 (-5.97%) | **7.21** | **-20.24%** | **2.0548×** |
| **Renewable Utilization (%)** | 88.13% | 90.06% | 89.26% | **92.49%** | **+4.36 pp** | Full-spectrum lift |
| **Composite Core SAMI** | — | — | — | **6/6 Super-Additive** | — | **1.6387×** |

- **Annualized Citywide Impact (Donghai Metro Benchmark)**: **42,885.09 tCO₂/year avoided** and **¥131.43M CNY/year (~$18.25M USD/year)** in direct socioeconomic value (including conservative commercial cash-flow IRR of **31.11%** with **2.44-year** static payback and **zero** operating-stage government subsidy).

---

## 🖥️ Interactive Digital Twin Screenshots

| Compound Crisis Split-Screen Command Cockpit | Trusted Data Space Privacy & Compliance Modal |
| :---: | :---: |
| ![Compound Crisis Twin](assets/screen_compound_cockpit.png) | ![Privacy Audit Modal](assets/screen_trust_modal.png) |

---

## 🔒 Trusted Data Space & Privacy Architecture

- **100% Transparent Data Provenance**: Uses a high-fidelity physics-coupled synthetic benchmark (`Donghai Metro`, 6 functional zones × 90 days hourly = 12,960 records) calibrated to real urban thermodynamics, PV/wind physics, and EV queueing laws. Zero real personal mobility trajectories or proprietary utility secrets are used.
- **Automated Compliance Verification (`governance/tests/test_privacy_sanitizer.py`, 8/8 PASS)**:
  - PII Removal Rate: **100.0%** (0 regex/blacklist hits across all released artifacts)
  - Anonymity Guarantees: **`k_min = 11` (target ≥ 5)**, **`l_min = 4` (target ≥ 3)**
  - Differential Privacy Budget: **Global `ε = 2.0`** (Energy `1.2` + Mobility `0.8`, Public Weather `0.0`)
  - Utility Retention: **96.88%** (Net load Pearson `r = 0.99839`, 5D Data Quality **100.0 / 100**)

---

## 🚀 Quick Start & Full Reproducibility (No GPU Required)

```bash
# 1. Install lightweight scientific Python dependencies
pip install -r requirements.txt

# 2. Verify privacy sanitization pipeline & run 8/8 unit tests
python governance/src/privacy_sanitizer.py
python -m unittest discover -s governance/tests -v

# 3. Reproduce 4-arm ablation experiments (bit-identical SHA256 across hash seeds)
python fusion_core/run_ablation_experiments.py
python fusion_core/plot_multiplier_charts.py

# 4. Launch the interactive digital twin locally (or just double-click index.html!)
python -m http.server 8088
# Open http://127.0.0.1:8088
```

---

## 🤖 Open-Source & AI Tooling Disclosure
Built during the Dec 1–7, 2026 hackathon sprint using Python (`numpy`, `pandas`, `scipy` HiGHS, `scikit-learn`, `matplotlib`), vanilla HTML5/CSS3/SVG/Canvas, and AI-assisted multi-agent coding orchestration (`Antigravity` / Gemini). All physics models, optimization constraints, privacy proofs, and ablation outputs are 100% locally executed, deterministically verified, and open-sourced under the MIT License.
