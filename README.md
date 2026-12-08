# When a Pre-trained Model Plans the Promotion
### Can a zero-shot foundation model match a tuned retail pipeline when promotions hit?
*Advanced Deep Learning & ML (MSBA, UT Austin), Fall 2026 · Corporación Favorita (Ecuador, 2013–2017)*
*Team: Manas Ayyalaraju · Medha Bharadwaj · Juan Diego Corrales · Martin Gomez · Gerard Setiohardjo*

---

## 1. The project in one minute

**The business problem.** Every few days, a store manager decides how many units of each product to order.
Order too few and the shelf is empty (lost sales, wasted promotion spend). Order too many and perishables spoil.
**Promotions make this hardest**: on the first days of a promotion, an item sells about **2.2× its normal volume**
in our data, and that spike is exactly where a forecast is most likely to fail.

**The question.** Pretrained time-series **foundation models** (TimesFM, Chronos) can forecast any series
*zero-shot*, with no training on the retailer's data. Given the promotion calendar, are they as good as models
built specifically for this retailer (classical statistical models and a tuned LightGBM)? And what is the
difference worth in empty shelves and spoiled stock?

| Research question | Short answer (final test window, W6) |
|---|---|
| **RQ1.** Does giving a foundation model the promotion calendar help it forecast promotion spikes? | **Yes, a lot, but not enough.** TimesFM-3's error on promotion days 1–3 falls by ~25% (RMSLE 0.801 → 0.603). It still forecasts only **~63% of the real promotion volume** (48% without the calendar). |
| **RQ2.** Which model wins, overall and by product type? | **A statistical tie at the top.** Corrected TimesFM-3 (0.640) and tuned LightGBM (0.643) cannot be told apart; both clearly beat the best statistical model (ADL, 0.657). TimesFM-3 is better on smooth, erratic and high-volume items; LightGBM on low-volume items; 11 of 15 slices are ties. |
| **RQ3.** What is the difference worth to the store? | In a simulated store, foundation-model forecasts cost **~21% less** than LightGBM (stockouts + spoilage + holding). **But almost all of that gap comes from how orders are placed** (from the model's own 90th-percentile forecast), not from better point forecasts. See [§6](#6-results). |

**Bottom line for a retailer:** a zero-shot foundation model, given the promotion calendar and a light
correction step, forecasts as accurately as a tuned in-house pipeline, without any model training. Its real
business edge is that it produces **calibrated ranges** ("38 units, rarely more than 45"), and ordering from that
range reduces stockouts. All costs are simulated under stated assumptions (§5.5).

---

## 2. How to read this repository

The work is a pipeline of **eight notebooks**. Each one reads the shared files produced before it and writes its
own outputs, so you can read any notebook on its own once you know where its inputs come from.

```
 01 Data preparation ─► outputs/  panel · series_meta · windows · feature_dictionary
                             │
        ┌────────────────────┼──────────────────────┐
        ▼                    ▼                      ▼
 02 Statistical models   03 LightGBM + hybrid   04 Foundation models (GPU)
  (8 model families)      (tuned on retailer)    (TimesFM / Chronos, zero-shot)
        │                    │  ▲                   │
        │                    │  └── hybrid needs 04's forecasts
        └──────────► outputs/forecasts/<model>__<variant>.parquet  (same format for all)
                             │
                             ▼
                 05 Evaluation ─► accuracy by slice, calibrated intervals   (RQ1, RQ2)
                             │
                             ▼
                 06 Business impact ─► inventory simulation, costs          (RQ3)
                             │
                             ▼
                 07 Uncertainty ─► 95% ranges for every result and every model gap
                             │
                             ▼
                 08 Blog visuals ─► figures and tables for the report
```

| # | Notebook | Business question it answers | Main outputs |
|---|---|---|---|
| 01 | `01_Data_Preparation` | What data does a manager actually have, and when? | `outputs/panel.parquet`, `series_meta.parquet`, `windows.json`, `feature_dictionary.csv` |
| 02 | `02_Statistical_Models` | How well do classic forecasting methods do? | 8 forecast files in `outputs/forecasts/` |
| 03 | `03_LightGBM` | How well does a model trained on this retailer do? Can it fix the foundation model's mistakes? | `lightgbm__default`, `hybrid__default`, `lgbm_recipe.json` |
| 04 | `04_Foundation_Models` | How well do pretrained models do with no training, with and without the promotion calendar? | 20 forecast files, `fm_recipe.json` |
| 05 | `05_Evaluation` | Who is most accurate, where, and are the uncertainty ranges honest? | `outputs/evaluation/` |
| 06 | `06_Business_Impact` | Which forecasts lead to the cheapest store operation? | `outputs/business_impact/` |
| 07 | `07_Uncertainty` | Are the differences real, or could they be luck? | `outputs/uncertainty/` |
| 08 | `08_Blog_Visuals` | How do we show it? | `outputs/blog_visuals/` (figures + `blog_tables.md`) |

---

## 3. The data and how it was prepared (Notebook 01)

**Source.** Kaggle *Corporación Favorita Grocery Sales Forecasting*: daily unit sales for ~175,000
product-store pairs (2013–2017), plus promotions, holidays, oil prices, store transactions and product attributes.

**The sample: 2,000 product-store series, chosen on purpose.**
- 148,077 series were eligible (at least 28 days of history and a sale in the 28 days before 11 May 2017).
- They were split into **36 groups** by four business questions: sales volume (low/mid/high), perishable or not,
  promotion frequency (never / occasional / frequent) and new product (< 180 days of history). 55–56 series were
  drawn from each group (seed 42).
- *Why:* a random sample would be ~6% new products and ~22% perishables, too few to say anything about them.
  Equal groups make every slice large enough to study.
- **Design weights** record how many real series each sampled one stands for, so chain-wide numbers are not
  distorted by the over-sampling (like weighting a poll). Slice results use the plain sample; chain-wide claims
  use the weights.

**Cleaning that changes results.**
| Issue in the raw data | What we did | Why it matters |
|---|---|---|
| Days with no sale are simply missing (35.7% of rows) | Filled with **0**, but only from each product's first sale | Otherwise models believe items always sell; but a product not yet launched had no demand, not zero demand |
| Promotions not recorded before April 2014 and unknown on zero-sales days | Set to 0 and flagged `promo_known = 0` | Promotion-aware models start training in April 2014 |
| Store closures | Flagged `store_closed` | A zero on a closed day means "doors shut", not "no demand" |
| Returns (negative sales) | Clipped to 0 | Very rare (< 0.01% of rows) |
| Holidays | Mapped to the stores they affect (national / regional / local), transferred holidays moved | A local holiday should only affect that city's stores |

**Every column is labelled by *when a manager would know it*** (`feature_dictionary.csv`):
- `known_future`: promotion calendar, holidays, day of week, paydays. Planned in advance, so allowed in the forecast.
- `past_only`: oil price, store transactions. Only known up to today, never for future days.
- `static`: product and store attributes.
- `flag`: data-quality markers, never used as features.

**What the data looks like.** Most series are **not** smooth: using the standard demand classification
(how often an item sells × how much quantities vary), the sample has 661 intermittent, 513 lumpy, 468 smooth and
358 erratic series. That is why the project includes models designed for sparse demand (Croston, TSB).

---

## 4. The evaluation design: a fair exam with no peeking

> ⭐ **This is the most important design decision in the project.** Every result depends on it.

The Kaggle test file has no sales, so we carve **six 16-day windows** from the end of the data and replay
mid-2017 six times. In each window we "freeze the calendar" at a cutoff, let each model see only the past
(plus the promotion and holiday calendar for the next 16 days), forecast all 16 days at once, then compare with
what actually sold.

| Window | Forecast days (2017) | Role | What happens here |
|---|---|---|---|
| W1–W4 | 12 May – 14 Jul | **Practice** | Try settings, pick the best, learn systematic corrections. Then **freeze** the recipe. |
| W5 | 15 – 30 Jul | **Uncertainty** | Run the frozen recipe on unseen days and measure how wrong it typically is → prediction intervals and safety stock. Nothing is tuned. |
| W6 | 31 Jul – 15 Aug | **Final exam** | Every model runs once. **All reported results are W6.** |

**Why three separate roles?** If the same days were used to tune a model *and* to measure its error, the error
would look too small, the store would hold too little safety stock and run out more often than planned. Each step
only uses data the previous steps never touched.

**Leakage protection is built into the code.** All notebooks split data through one shared function,
`origin_view()` in `project_utils.py`, which hands a model only what a manager would know at the cutoff and stops
with an error if a future value slips in. Forecasts are saved through `save_forecasts()`, which rejects files with
missing series, missing days or negative values.

**One tuning metric for everyone:** perishable-weighted **RMSLE** averaged over W1–W4 (the original Kaggle
competition metric). Perishable items count 1.25× because a wrong yogurt forecast costs more than a wrong canned
good forecast. Using one metric means no model looks better just because it was tuned on a friendlier yardstick.

---

## 5. The models, step by step

### 5.1 Statistical models (Notebook 02)
Classic, per-series forecasting methods, added at the professor's request as the "is a simple model enough?" test.

| Model | Idea in one line |
|---|---|
| Seasonal naive | Next Tuesday = last Tuesday |
| Moving average | Average of the last 14 days |
| AR | Regression on the last 7 days (log scale) |
| ETS | Exponential smoothing: recent days weigh more, with a weekly pattern |
| ARIMA | Models trends and autocorrelation; **does not see promotions** |
| **ADL** | A per-series regression on recent sales **plus the promotion and holiday calendar**: the statistical model that "knows" about promotions |
| Croston-SBA, TSB | Built for products that sell on only some days: forecast how often and how much separately |

- **How they were tuned:** each model's coefficients are re-estimated at every cutoff; its *settings* (look-back
  length, units vs log scale, lags) are chosen once on W1–W4 and frozen. Look-back is measured in rolling 91-day
  quarters so every window gets the same amount of history.
- **Findings on practice windows:** the model family matters far more than its settings (best vs second-best
  setting within a family differ by at most 0.001). The log scale helps ETS, AR and ARIMA. **ADL is the best
  statistical model**, and most of its advantage comes from promotion days. Croston/TSB do not win on sparse items
  under RMSLE, because RMSLE rewards forecasts near a typical (often zero) day.
- ⚠️ **Decision: ARIMA uses a capped search in the final run.** The full search would have taken many hours on a
  laptop; the capped version costs only +0.0016 RMSLE on a test subset and is named `arima__log_input_capped` so
  nobody mistakes it for the full search.

### 5.2 LightGBM: the tuned retailer pipeline (Notebook 03)
A **gradient-boosted decision tree** model, the standard tool in retail forecasting competitions.

- **One global model for all 2,000 series.** A pattern learned on one yogurt (e.g. "promotion starts on perishables
  jump") can help another. Product and store IDs enter as categorical features.
- **Direct multi-horizon design.** Each training row is one series × one historical cutoff × one horizon day
  (1–16), with the horizon as a feature. The model never feeds its own forecasts back in, so errors do not compound.
- **Features:** the known-future calendar and promotion columns, static attributes, and sales summaries anchored
  to the cutoff (last sale, lags, rolling means, standard deviations, share of zero days, history length).
- **Training data:** 357,472 rows built from 16 historical cutoffs spaced four weeks apart. A row is used only if
  all 16 of its answer days were already known at that window's cutoff.
- **Target:** `log(1 + sales)` with squared error, which matches the RMSLE scale.
- **Leakage test:** future sales, oil and transactions were overwritten with 999,999 and the features had to stay
  identical. They did.
- **Tuning (W1–W4):** 2 training spans × 2 tree sizes. Frozen: 364 days of training cutoffs, 31 leaves, 350 trees
  (practice RMSLE 0.677 vs 0.691 for uncorrected TimesFM-3 and 0.707 for ADL).

**The hybrid** ("generalist + local specialist"): LightGBM learns the foundation model's mistakes, and the final
forecast is *foundation forecast + strength × predicted mistake*. The strength (0, 0.5 or 1) was chosen by
leave-one-window-out tests on W1–W4.
- ⚠️ **Result: the best strength was 0.** The learned corrections did not help on held-out practice windows, so
  `hybrid__default` is **identical** to the uncorrected TimesFM-3 forecast (verified in Notebook 05: max difference
  0.0 units). This is a genuine no-improvement finding for this hybrid design, not a bug. It also turns out to be a
  useful control experiment in the business simulation (§6, RQ3).

### 5.3 Foundation models: zero-shot (Notebook 04)
Large models pretrained on millions of time series. **They are not trained on Favorita data at all**: they read a
series' history (and optional calendar covariates) and forecast directly.

| Model | Inputs | Purpose |
|---|---|---|
| **TimesFM-3** (Google), `with_promo` | Sales history + promotion calendar + calendar/holidays | Main contender |
| **TimesFM-3**, `no_promo` | Sales history + calendar/holidays only | Ablation: what is the promotion calendar worth? (RQ1) |
| **Chronos-2** (Amazon), `with_promo` / `no_promo` | Same two set-ups | Second foundation model |
| **TimesFM-2.5** | Sales history only | Univariate reference |

Each model sees up to the last **1,024 days** (more than a year of seasonality, all after promotions started being
recorded). Run on a Colab T4 GPU in about 94 minutes.

**Adapting a generalist to this retailer** (professor's feedback):
- **Input pre-processing.** Sales on store-closed days are interpolated so closures do not look like zero demand.
  Units vs log scale were both tried; **units won for every model**, because foundation models already rescale each
  series internally.
- **Output correction.** On W1–W4, measure each model's average error in each situation (promotion phase ×
  perishable × demand pattern) and apply it as a fixed multiplicative fix, like a kitchen scale that always reads
  2 kg light. Guards: shrinkage for small groups, a cap, and leave-one-window-out validation. Corrected files end
  in `_postproc`. Corrections improved every model on unseen practice windows.
- ⚠️ **Decision: the clean promotion test (RQ1) uses only the *uncorrected* files.** The correction groups include
  promotion phase, so a corrected `no_promo` model indirectly knows about promotions.
- **Quantiles.** Foundation models output a range, not just a number. TimesFM gives the 10th–90th percentiles,
  Chronos-2 the 2.5th–97.5th. The point forecast `yhat` is the **median**, which on practice windows added up to only
  82–90% of actual sales. This matters for ordering (§5.5).
- *Licence note:* TimesFM-3 weights are for non-commercial use (fine for coursework; a retailer would use Google
  Cloud).

### 5.4 Evaluation (Notebook 05)
Scores **20 model variants** on W6 (the 10 extra raw/log input-scale files from Notebook 04 are evidence, not
separate models).

| Metric | What it tells a manager |
|---|---|
| **Weighted RMSLE** (primary) | Typical *relative* error, with perishables counted 1.25×; a miss of 5 on an item selling 10 counts more than on one selling 300 |
| **WAPE** | Total units missed ÷ total units sold |
| **MASE** | Error relative to "same day last week"; < 1 means better than that rule |
| **Interval coverage** | Does an "80% range" really contain the actual sales 80% of the time? |
| **Pinball loss** | Accuracy of each forecast quantile (for models that produce them) |

- Results are broken down by **promotion phase** (regular / promotion days 1–3 / day 4+ / week after), perishable,
  new vs established product, demand pattern and volume.
- **Uncertainty calibration with W5 (conformal prediction).** For each model, measure on W5 how far actual sales
  fell outside its 80% and 95% ranges, and widen the W6 ranges by that amount (separately for perishables). Models
  without native quantiles get ranges built around their point forecast.
- **Robustness checks:** results without the 212 series that stopped selling in W6, and without store-closed days.

### 5.5 Business impact: inventory simulation (Notebook 06)
Turns forecasts into store decisions and prices the consequences. **The data has no costs, shelf lives, stock
levels or lead times, so all of these are assumptions**, tested over several scenarios.

How the simulated store works, day by day through W6, for every product:
1. Each morning, expired units are thrown away (**spoilage**) and any scheduled delivery arrives.
2. Customers buy what is on the shelf, oldest units first (FIFO). Real W6 sales play the customers; unmet sales
   are **stockouts**.
3. Every 3 days the store orders: *forecast for the next cycle + safety buffer − usable stock on hand*.

| Assumption (base case) | Value |
|---|---|
| Ordering frequency, lead time, opening stock | Every 3 days, immediate delivery, zero opening stock |
| Shelf life | 5 days perishable, 30 days non-perishable |
| Costs (hypothetical cost units) | Stockout 5 / unit · perishable spoilage 2 · non-perishable disposal 0.5 · holding 0.04 / unit / day · leftover stock at the end 0.35 |
| Sensitivity scenarios | Daily and weekly ordering, shorter and longer shelf life, higher stockout cost, higher waste cost |

- **What is ordered:** models with quantiles order from their **90th percentile**; point-only models (statistical,
  LightGBM, hybrid) order from their point forecast. Both then add a safety buffer measured on W5 (the 90th
  percentile of past under-forecasts, by perishable × demand pattern). W6 outcomes never influence orders.
- Results are reported as **cost per 100 units sold**, design-weighted, so large and small items compare fairly.

### 5.6 How sure are we? (Notebook 07)
A single W6 number cannot say whether a 0.003 gap is a real win or luck. Notebook 07 re-draws the 2,000 products
**2,000 times with replacement**, within the 36 sampling groups, and re-scores every model on each re-draw
(*stratified paired bootstrap*). This gives a 95% range for every result and, more importantly, for the
**difference between two models**. If that range includes zero, the two models are a tie on this evidence.
It first checks that every point estimate exactly matches Notebooks 05 and 06.
*Not covered:* which weeks were tested (W5 is used as a second check), day-level shocks shared by all products, and
the cost assumptions (covered by Notebook 06's scenarios). True uncertainty is somewhat larger.

---

## 6. Results

All numbers are **W6, the final exam**, with 95% ranges from Notebook 07. Full tables:
`outputs/blog_visuals/blog_tables.md`.

**Accuracy (weighted RMSLE, lower is better).**
| Model | Family | W6 error [95% range] | vs LightGBM |
|---|---|---|---|
| TimesFM-3 + promo (corrected) | Foundation, zero-shot | **0.640** [0.624, 0.657] | −0.003 [−0.008, +0.003] → **tie** |
| LightGBM | Trained on retailer | **0.643** [0.627, 0.658] | — |
| TimesFM-3 + promo (uncorrected) = Hybrid | Foundation / trained | 0.647 | +0.004 → tie |
| ADL (best statistical) | Statistical | 0.657 [0.643, 0.672] | +0.015 → **LightGBM better** |
| Chronos-2 + promo | Foundation, zero-shot | 0.670 | +0.028 → LightGBM better |
| ETS (log) | Statistical | 0.684 | +0.042 → LightGBM better |
| Seasonal naive | Rule of thumb | 0.876 | +0.233 |

**RQ1, the promotion calendar.** Uncorrected models, promotion days 1–3 (1,180 rows):
- TimesFM-3: error 0.801 → **0.603** with the calendar (−25% [−28%, −21%]); share of real sales forecast 48% → **63%**.
- Chronos-2: 0.847 → 0.713 (−16%); share 49% → 61%.
- On regular days the calendar changes almost nothing (0.640 → 0.638).
- **Takeaway:** the models clearly use the calendar, but still under-forecast spikes by about a third. The output
  correction closes part of that gap (TimesFM-3 promotion days 1–3: 0.603 → 0.587).

**RQ2, where each model wins** (paired gap LightGBM vs corrected TimesFM-3, by slice):
- **TimesFM-3 better:** smooth items, erratic items, high-volume items.
- **LightGBM better:** low-volume items.
- **Tie:** 11 of 15 slices, including perishables, promotion days and new products.
- Chronos-2 is the weakest foundation model, with its largest gap on products with short histories.
- The top-line tie between corrected TimesFM-3 and LightGBM repeats on W5, the other untouched window.

**Uncertainty ranges.** After W5 calibration, every model's 80% range covers about 80–85% of actual W6 sales (79.7–85.1%), so the
calibration works. Foundation-model ranges are wider (9–12 units vs ~6 for point-based ranges) but come from the
model itself, which pays off in ordering.

**RQ3, business impact** (base case, cost per 100 units sold):
| Model | Cost [95% range] | vs LightGBM | Sales lost to empty shelves |
|---|---|---|---|
| TimesFM-2.5 (corrected) | **47.9** [34.1, 69.9] | −22% [−31%, −14%] | 5.0% |
| TimesFM-3 + promo (corrected) | 48.7 [35.1, 70.5] | −21% [−31%, −11%] | 5.2% |
| TSB (best statistical) | 56.5 | −8% | 6.8% |
| Hybrid (= TimesFM-3 point forecast) | 60.8 | −1% [−12%, +12%] | 8.8% |
| LightGBM | 61.5 [44.2, 86.1] | — | 8.6% |

> ⭐ **Critical caveat: the ordering rule drives the cost gap.** The hybrid's forecast is *identical* to
> uncorrected TimesFM-3, yet it costs **+20% [+12%, +31%]** more, because it orders from the point forecast
> instead of the 90th percentile. With the same ordering rule, TimesFM-3's forecast performs about the same as
> LightGBM's (−1%). So the business value comes from the foundation models' **native, calibrated ranges**, not from
> better point forecasts. A fair next step is to give LightGBM a quantile objective and compare again.

**Sensitivity.** Foundation models stay cheapest with daily ordering (−28% vs LightGBM), longer shelf life (−25%),
higher stockout cost (−31%) and higher waste cost (−17%). The advantage shrinks with very short perishable shelf
life (−7%) and **reverses with weekly ordering** (+7%; the hybrid is cheapest), because ordering a week of
90th-percentile demand over-stocks and spoils.

---

## 7. Critical decisions

The choices below shape every result. Each one is a trade-off we made on purpose.

**How the test was kept fair**
| Decision | Why it matters | Where |
|---|---|---|
| Separate windows for practice (W1–W4), uncertainty (W5) and the final exam (W6) | Tuning and testing on the same days would make errors, and the safety stock built from them, look too small | All notebooks |
| Every data split goes through one function, `origin_view()`, and every column is labelled by when a manager would know it | A model can never use tomorrow's sales, transactions or oil price to forecast today | 01, all models |
| The sample was chosen using only data up to the first cutoff | Picking products we already know survived to August would make forecasting look easier than it is | 01 |
| One tuning metric (perishable-weighted RMSLE) for every model | No model looks better just because it was tuned on a friendlier yardstick | 02–04 |
| 95% bootstrap ranges on every comparison | Separates real differences from luck; the TimesFM-3 vs LightGBM gap turned out to be a tie | 07 |

**How the data was shaped**
| Decision | Why it matters | Where |
|---|---|---|
| A stratified sample of 2,000 series, with design weights | Every business slice (perishable, new, promoted…) is large enough to study, and chain-wide numbers stay unbiased | 01 |
| Missing days filled with zero, but only after each product's first sale | Models learn real no-sale days without inventing demand before a product was launched | 01 |

**How the models were built and compared**
| Decision | Why it matters | Where |
|---|---|---|
| Foundation-model corrections learned only on W1–W4 | Adapts a generalist model to this retailer without leaking into the test | 04 |
| The promotion test (RQ1) uses only uncorrected foundation-model forecasts | The corrections use promotion phase, so a corrected `no_promo` model is not really promotion-blind | 04, 05 |
| ARIMA's final run uses a capped search | Saves many hours of compute, at a cost of only +0.0016 RMSLE on a test subset | 02 |
| Hybrid correction strength frozen at 0 | The correction did not help on held-out practice windows, so it was not forced in | 03 |

**How forecasts were turned into money**
| Decision | Why it matters | Where |
|---|---|---|
| Order from the 90th-percentile forecast when a model has one, plus a safety buffer measured on W5 | Median forecasts under-order. But this rule explains most of the foundation models' cost advantage (§6) | 06 |
| Costs, shelf lives and ordering schedules are assumptions | The data has none of them, so results are simulated cost units, tested across 7 scenarios | 06 |

**Main limitations.** Recorded sales understate demand when shelves were empty; we know *whether* an item was
promoted, not the discount depth; all windows are May–August 2017 (no Christmas test); LightGBM was trained on the
2,000 sampled series only; forecasts are not refreshed during the simulated 16 days; promotion effects are
predictive, not causal; TimesFM-3 has no 2.5% / 97.5% quantiles, so its 95% ranges rely on the W5 calibration.

---

## 8. How to run it

**No need to run anything to read the results.** The repository includes the prepared dataset, every saved
forecast and every result table and figure in `outputs/`, and each notebook keeps its outputs.

**Setup**
```bash
pip install -r requirements.txt      # pinned versions; Python ≥ 3.11
```

| Notebook | Runs from this repository? | Where | Approx. time | Notes |
|---|---|---|---|---|
| 01 Data preparation | Needs the raw data | Laptop or Kaggle | — | Download the [Kaggle Favorita data](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data) (~5 GB unzipped) and set `LOCAL_DATA_DIR` in the setup cell to the folder holding the ZIP. Its results are already in `outputs/`. |
| 02 Statistical models | ✅ | Laptop CPU | Long; the final ARIMA run alone takes 71 min | Progress is cached in `cache_02/`; a restart resumes |
| 03 LightGBM + hybrid | ✅ | Laptop CPU | — | Cached in `lgbm_cache/` |
| 04 Foundation models | ✅ | GPU (Colab T4 or Kaggle) | ~94 min | On the GPU machine: `pip install "timesfm[torch]==3.0.2" "chronos-forecasting==2.3.2"`. On Colab, put the repository in Google Drive and set `COLAB_PROJECT_DIR` in the setup cell. |
| 05 Evaluation | ✅ | Laptop CPU or Colab | — | **On a laptop, skip the first code cell** (Colab ZIP upload) and the last one (Colab download). On Colab, run them and upload a ZIP of this repository. |
| 06 Business impact | ✅ | Laptop CPU or Colab | — | Same as 05 |
| 07 Uncertainty | ✅ | Laptop CPU | ~2 min | Run before 08 |
| 08 Blog visuals | ✅ | Laptop CPU | < 1 min | Reads only saved results |

Run each notebook from the repository folder: they look for `project_utils.py` and `outputs/` beside them.
Re-running a notebook overwrites its own files in `outputs/` with the same results.

Every model notebook follows the same loop, through the shared helper file:
```python
from project_utils import load_outputs, origin_view, save_forecasts
P = load_outputs()
for w in P.windows.itertuples():
    history, future_X, future_y, stats = origin_view(P.panel, w.cutoff, P.fdict)
    # fit on history, predict with future_X  →  unique_id, ds, yhat (+ optional quantiles)
save_forecasts(forecasts, model="ets", variant="default", P=P)
```

---

**Pretrained models and key libraries:** TimesFM-3 / TimesFM-2.5 (Google Research) · Chronos-2 (Amazon) ·
LightGBM (Microsoft) · StatsForecast (Nixtla).
