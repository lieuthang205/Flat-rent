# 🏙️ Sydney Flat Rent Valuation & Counterfactual Parking Pricing

**Microburbs Hackathon 2026 (Task 4: City of Sydney Rents) • Team Quantum**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](model_train.py)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E?logo=scikitlearn&logoColor=white)](model_train.py)
[![Median Error](https://img.shields.io/badge/Held--out%20Median%20Error-%2442.50%2Fwk-10B981)](#-held-out-validation-performance)
[![Error Reduction](https://img.shields.io/badge/vs.%20Benchmark--50.6%25%20Error-0284C7)](#-held-out-validation-performance)
[![R2](https://img.shields.io/badge/R%C2%B2-0.906-6366F1)](#-held-out-validation-performance)

> **Predicts weekly asking rent *with* and *without* a dedicated car space for all 65,777 apartments across the 33 suburbs of the City of Sydney** — cutting held-out median error in half compared to the Microburbs reference benchmark (**$42.50/wk** vs. **$86.00/wk**) while guaranteeing economically consistent counterfactual parking premiums.

---

## 📊 Executive Summary (At a Glance)

| Metric | Team Quantum | Microburbs Benchmark | Naive Baseline (Suburb × Bed) | Impact |
| :--- | :---: | :---: | :---: | :--- |
| **Median Absolute Error** *(Primary)* | **$42.50 / wk** | $86.00 / wk | $180.00 / wk | **-50.6%** vs. Microburbs (**4.2×** better than baseline) |
| **Predictions Within $100 / wk** | **80.96%** | 55.21% | 28.99% | **+25.75 pp** accuracy gain |
| **Explained Variance ($R^2$)** | **0.906** | 0.645 | 0.355 | Explains **90.6%** of market variance |
| **MAPE / MAE / RMSE** | **6.75% / $68.67 / $124.84** | — | 23.40% / $227.81 / $327.25 | Evaluated strictly out-of-time (`Jun–Jul 2026`, $N=2,653$) |
| **Median Parking Premium** | **+$36.50 / wk** *(~$1,898/yr)* | — | — | Scales non-linearly from **+$20.50** (Studio) to **+$78.00/wk** (3 Bed) |

---

## 🚀 Key Deliverables & Demo

| Asset | Description |
| :--- | :--- |
| 🐍 **[`model_train.py`](model_train.py)** | End-to-end reproducible training, strict out-of-time backtesting, contract verification, and counterfactual inference pipeline (supports local & Microsoft Fabric/PySpark). |
| 📈 **[`report.html`](report.html)** | Standalone publication-style analytical report ([Preview rendered HTML](https://htmlpreview.github.io/?https://github.com/lieuthang205/Flat-rent/blob/main/report.html)). |
| 🎥 **[`demo.mp4`](demo.mp4)** & **[`pitch.mp4`](pitch.mp4)** | Walkthrough demo and hackathon pitch presentation. |
| 📄 **[`rents_quantum.csv`](rents_quantum.csv)** | Complete counterfactual rent forecasts for all **65,777 `gnaf_id` flats** (0 NaNs, `$0.50` increments, `rent_with_car_space >= rent_without_car_space` for 100% of flats). |

---

## 🧠 Architecture: 3-Stage Decoupled ML Optimization Pipeline

Tree-based models excel at spatial non-linearities but **cannot extrapolate time trends** (step functions), while raw 14-year lease histories (2012–2026) mix macro inflation with property quality. We decoupled the problem into three coupled optimization stages:

```mermaid
flowchart LR
    A["<b>Stage 1: Macro Time-Series</b><br/>Bedroom-adjusted monthly log-rent index<br/>Additive Holt-Winters tuned via <b>L-BFGS-B</b><br/>(α=0.848, β=0.010, γ=0.990)<br/>→ De-trended residual: lp_dt = ln(P) − I_t"]
    --> B["<b>Stage 2: Causal Feature Engineering</b><br/>Strictly chronological expanding window (τ < t)<br/>3-tier priors: Unit → Building×Bed → Building<br/>+ 2,281 Census Meshblocks & CBD distance<br/>→ 28 leakage-free features"]
    --> C["<b>Stage 3: Constrained L1 GBDT</b><br/>HistGradientBoosting (loss='absolute_error')<br/>Monotonic constraints (+1) on Car & Beds<br/>Early stopping + Native NaN fallback<br/>→ Counterfactual scoring (c=1 vs c=0)"]
```

### Why This Works ("The Clever Step")
1. **Macro De-Trending via `L-BFGS-B` Holt-Winters:** Converts every lease from `2012–2026` into a time-invariant quality residual (`lp_dt = ln(price) - index_month`), allowing the model to leverage all **105,594** historical leases without inflation distortion while projecting accurately to the **Aug–Sep 2026** scoring window.
2. **Strictly Causal (Zero-Leakage) Multi-Level Priors:** Using chronologically sorted `shift(1)` / `cumsum` aggregations (`τ < t`), each advert only sees strictly prior history at three spatial tiers: exact unit (`own_prev_lp`), same building × bedroom count (`bld_bed_prev_lp`), and whole building (`bld_prev_lp`). Native NaN routing automatically falls back to building/suburb priors for newly built flats. This step alone cut median error from **$180.00/wk → $42.50/wk**.
3. **Metric-Aligned L1 Optimization & Monotonic Counterfactuals:** Training `HistGradientBoostingRegressor` directly under `loss="absolute_error"` targets the conditional median (matching the hackathon's **Median Absolute Error** metric and resisting luxury penthouse outliers). Enforcing `monotonic_cst = +1` on `car_flag`, `car_spaces_f`, `bedrooms_f`, and `bathrooms_f` guarantees economically rational counterfactual pricing across all 65,777 flats.

---

## 📈 Held-Out Validation Performance

All validation strictly enforces the **31 July 2026 temporal cutoff** with zero future leakage:

| Validation Split | Adverts ($N$) | Median Abs Error | Within $100/wk | MAE | RMSE | MAPE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train ≤ 31 May 2026 → Test Jun–Jul 2026** | **2,653** | **$42.50 / wk** | **80.96%** | **$68.67** | **$124.84** | **6.75%** | **0.906** |
| ↳ *Without Car Space (`car_flag = 0`)* | *1,176* | *$34.00 / wk* | *87.67%* | *$50.70* | *$74.31* | *6.11%* | *0.921* |
| ↳ *With Car Space (`car_flag = 1`)* | *1,416* | *$53.00 / wk* | *75.71%* | *$83.60* | *$154.42* | *7.29%* | *0.881* |
| **Train ≤ 30 Apr 2026 → Test May–Jul 2026** | **3,866** | **$45.50 / wk** | **79.98%** | **$70.57** | **$129.17** | **6.98%** | **0.898** |
| *Microburbs Reference Benchmark* | — | *$86.00 / wk* | *55.21%* | — | — | — | *0.645* |
| *Suburb × Bedroom Median (Naive)* | *2,653* | *$180.00 / wk* | *28.99%* | *$227.81* | *$327.25* | *23.40%* | *0.355* |

---

## 💡 Market Insights: Counterfactual Parking Premium (Aug–Sep 2026)

Scoring all **65,777 flats** under both `car_flag = 0` and `car_flag = 1` reveals that parking value is strongly non-linear with apartment size:

| Apartment Size | Historical Median (≤ Jul 2026) | Forecast Without Car | Forecast With Car | Median Parking Premium | Annualized Value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Studio (0 Bed)** | $430.00 / wk | $537.50 / wk | $556.00 / wk | **+$20.50 / wk** | +$1,066 / yr |
| **1 Bedroom** | $600.00 / wk | $776.50 / wk | $809.50 / wk | **+$32.50 / wk** | +$1,690 / yr |
| **2 Bedrooms** | $865.00 / wk | $1,064.00 / wk | $1,103.00 / wk | **+$40.50 / wk** | +$2,106 / yr |
| **3 Bedrooms** | $1,300.00 / wk | $1,500.00 / wk | $1,579.00 / wk | **+$78.00 / wk** | +$4,056 / yr |
| **4+ Bedrooms** | $1,550.00 / wk | $2,033.00 / wk | $2,392.50 / wk | **+$299.75 / wk** | +$15,587 / yr |
| **All 65,777 Flats (Overall)** | **$690.00 / wk** | **$907.00 / wk** | **$946.00 / wk** | **+$36.50 / wk** *(IQR $24–$55)* | **+$1,898 / yr** |

---

## 📂 Data & Quick Start

### Data Sources *(excluded per hackathon rules)*
1. `rents-input-flats-city-of-sydney.csv` — **65,777** target apartments with coordinates, attributes, floor level, and building metadata.
2. `rents-past-leases-city-of-sydney.csv` — **112,457** historical rental adverts (`2012-01-04` to `2026-07-31`), cleaned and linked to **105,594** flats.
3. `blocks-homes-and-people-2021-2026.csv` — **2,281** census meshblocks capturing 2021–2026 housing supply growth and population density.

### Run Locally
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the 3 hackathon CSV files in this directory (or set RENTS_DATA_DIR)
# 3. Run validation, counterfactual inference, and report generation
python model_train.py
```

Running `model_train.py` executes the out-of-time validation checks, verifies all submission contract assertions (65,777 rows, exact `gnaf_id` order, 0 NaNs, `$0.50` rounding), and outputs `rents_quantum.csv` and `report.html`.

---

## 👥 Team Quantum
Built for the **Microburbs Hackathon 2026** by **Team Quantum** — [Cao Thiên Quang](https://github.com/quangctk24419-dev) & [Lieu Thang](https://github.com/lieuthang205).
