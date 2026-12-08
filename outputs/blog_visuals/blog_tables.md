## Table 1. Final exam (W6): accuracy and simulated store cost, with 95% ranges
| Model | Family | Error, wRMSLE [95% range] | vs LightGBM | Store cost / 100 units [95% range] | Cost vs LightGBM | Sales lost to empty shelves |
|---|---|---|---|---|---|---|
| TimesFM-3 + promo (corrected) | Foundation model (zero-shot) | 0.640 [0.624, 0.657] | -0.003 [-0.008, 0.003] | 48.7 [35.1, 70.5] | -21% [-31%, -11%] | 5.2% |
| LightGBM | Trained on this retailer | 0.643 [0.627, 0.658] | — | 61.5 [44.2, 86.1] | — | 8.6% |
| Hybrid | Trained on this retailer | 0.647 [0.631, 0.664] | 0.004 [-0.001, 0.010] | 60.8 [44.0, 85.5] | -1% [-12%, +12%] | 8.8% |
| TimesFM-3 + promo | Foundation model (zero-shot) | 0.647 [0.631, 0.664] | 0.004 [-0.001, 0.010] | 50.7 [36.7, 72.4] | -18% [-28%, -6%] | 5.0% |
| TimesFM-2.5 (corrected) | Foundation model (zero-shot) | 0.649 [0.634, 0.666] | 0.007 [0.000, 0.013] | 47.9 [34.1, 69.9] | -22% [-31%, -14%] | 5.0% |
| TimesFM-3 no promo (corrected) | Foundation model (zero-shot) | 0.651 [0.635, 0.668] | 0.008 [0.002, 0.014] | 48.1 [34.6, 69.7] | -22% [-32%, -13%] | 4.8% |
| ADL | Statistical | 0.657 [0.643, 0.672] | 0.015 [0.008, 0.022] | 63.2 [46.1, 89.1] | +3% [-5%, +10%] | 8.8% |
| TimesFM-2.5 | Foundation model (zero-shot) | 0.665 [0.650, 0.683] | 0.023 [0.015, 0.030] | 53.1 [38.8, 74.8] | -14% [-23%, -2%] | 5.5% |
| Chronos-2 + promo (corrected) | Foundation model (zero-shot) | 0.666 [0.649, 0.682] | 0.023 [0.014, 0.032] | 51.2 [37.8, 72.3] | -17% [-26%, -7%] | 4.6% |
| TimesFM-3 no promo | Foundation model (zero-shot) | 0.667 [0.651, 0.686] | 0.025 [0.018, 0.032] | 52.3 [38.4, 74.0] | -15% [-26%, -3%] | 5.0% |
| Chronos-2 + promo | Foundation model (zero-shot) | 0.670 [0.654, 0.687] | 0.028 [0.019, 0.037] | 52.7 [38.9, 73.7] | -14% [-24%, -3%] | 4.5% |
| Chronos-2 no promo (corrected) | Foundation model (zero-shot) | 0.674 [0.657, 0.692] | 0.031 [0.022, 0.042] | 51.7 [38.0, 72.7] | -16% [-25%, -7%] | 4.6% |
| ARIMA (capped) | Statistical | 0.675 [0.658, 0.692] | 0.032 [0.025, 0.040] | 67.6 [49.5, 92.2] | +10% [-0%, +24%] | 9.4% |
| AR (log) | Statistical | 0.678 [0.662, 0.694] | 0.035 [0.027, 0.043] | 63.7 [46.9, 88.0] | +4% [-3%, +12%] | 8.6% |
| ETS (log) | Statistical | 0.684 [0.666, 0.705] | 0.042 [0.032, 0.052] | 69.0 [50.5, 93.7] | +12% [+3%, +25%] | 9.9% |
| Chronos-2 no promo | Foundation model (zero-shot) | 0.687 [0.669, 0.705] | 0.044 [0.034, 0.055] | 53.9 [40.1, 75.2] | -12% [-22%, +0%] | 4.7% |
| Moving average | Rule of thumb | 0.718 [0.698, 0.738] | 0.075 [0.063, 0.088] | 62.9 [47.0, 86.4] | +2% [-5%, +12%] | 9.0% |
| TSB | Statistical | 0.724 [0.706, 0.743] | 0.081 [0.070, 0.093] | 56.5 [41.5, 79.7] | -8% [-17%, +1%] | 6.8% |
| Croston SBA | Statistical | 0.814 [0.786, 0.845] | 0.172 [0.145, 0.199] | 61.6 [45.2, 86.3] | +0% [-6%, +7%] | 8.2% |
| Seasonal naive | Rule of thumb | 0.876 [0.856, 0.896] | 0.233 [0.221, 0.246] | 69.3 [53.8, 90.0] | +13% [+1%, +30%] | 8.6% |

## Table 2. Do the 80% ranges keep their promise? (W6, after W5 calibration)
| Model | Interval source | W6 coverage of 80% interval | Mean width (units) |
|---|---|---|---|
| Seasonal naive | point center | 81.3% | 7.4 |
| Moving average | point center | 81.8% | 7.0 |
| AR (log) | point center | 80.9% | 6.2 |
| ETS (log) | point center | 80.2% | 6.0 |
| ARIMA (capped) | point center | 80.6% | 6.2 |
| ADL | point center | 80.4% | 6.0 |
| Croston SBA | point center | 80.7% | 7.3 |
| TSB | point center | 80.2% | 6.8 |
| LightGBM | point center | 80.1% | 5.9 |
| Hybrid | point center | 80.3% | 5.7 |
| TimesFM-3 + promo | native quantiles | 83.1% | 9.5 |
| TimesFM-3 no promo | native quantiles | 83.3% | 10.0 |
| TimesFM-3 + promo (corrected) | native quantiles | 79.7% | 9.3 |
| TimesFM-3 no promo (corrected) | native quantiles | 85.1% | 9.7 |
| Chronos-2 + promo | native quantiles | 80.5% | 11.6 |
| Chronos-2 no promo | native quantiles | 80.4% | 11.9 |
| Chronos-2 + promo (corrected) | native quantiles | 80.7% | 11.8 |
| Chronos-2 no promo (corrected) | native quantiles | 81.1% | 12.1 |
| TimesFM-2.5 | native quantiles | 82.5% | 9.4 |
| TimesFM-2.5 (corrected) | native quantiles | 84.2% | 9.2 |

## Table 3. Pre-/post-processing of foundation models (W6)
| Model | Slice | Uncorrected | Corrected | Change |
|---|---|---|---|---|
| TimesFM-3 with promo | Overall | 0.647 | 0.64 | -1.1% |
| TimesFM-3 with promo | promo_day_1-3 | 0.603 | 0.587 | -2.6% |
| TimesFM-3 no promo (uses promo-aware corrections) | Overall | 0.667 | 0.651 | -2.5% |
| TimesFM-3 no promo (uses promo-aware corrections) | promo_day_1-3 | 0.801 | 0.653 | -18.5% |
| Chronos-2 with promo | Overall | 0.67 | 0.666 | -0.7% |
| Chronos-2 with promo | promo_day_1-3 | 0.713 | 0.648 | -9.1% |
| Chronos-2 no promo (uses promo-aware corrections) | Overall | 0.687 | 0.674 | -1.9% |
| Chronos-2 no promo (uses promo-aware corrections) | promo_day_1-3 | 0.847 | 0.677 | -20.1% |
| TimesFM-2.5 | Overall | 0.665 | 0.649 | -2.4% |
| TimesFM-2.5 | promo_day_1-3 | 0.783 | 0.63 | -19.5% |

## Table 4. Decision table by store operation (W6 simulation; single estimates)
| scenario | Best TimesFM | LightGBM | Best statistical | Cheapest overall | TimesFM vs LightGBM |
|---|---|---|---|---|---|
| Base case | TimesFM-2.5 (corrected) (47.9) | 61.5 | TSB (56.5) | TimesFM-2.5 (corrected) | -22% |
| Daily ordering | TimesFM-3 no promo (corrected) (46.7) | 64.6 | TSB (57.7) | TimesFM-3 no promo (corrected) | -28% |
| Weekly ordering | TimesFM-3 + promo (corrected) (157.1) | 146.6 | Seasonal naive (143.8) | Hybrid | 7% |
| Short perishables shelf life | TimesFM-3 + promo (corrected) (78.4) | 84.2 | Moving average (82.7) | TimesFM-3 + promo (corrected) | -7% |
| Long perishables shelf life | TimesFM-3 no promo (corrected) (43.6) | 58.4 | TSB (52.4) | TimesFM-3 no promo (corrected) | -25% |
| Higher stockout cost | TimesFM-3 no promo (corrected) (72.1) | 104.6 | TSB (90.3) | TimesFM-3 no promo (corrected) | -31% |
| Higher perishable waste cost | TimesFM-2.5 (corrected) (56.2) | 67.4 | TSB (64.3) | TimesFM-2.5 (corrected) | -17% |

## Table 5. Key head-to-head comparisons (paired, 95% range)
| metric | window | first | second | Estimate [95% range] | verdict |
|---|---|---|---|---|---|
| wRMSLE gap | W6 | TimesFM-3 + promo (corrected) | LightGBM | -0.0025 [-0.0081, 0.0029] | tie |
| wRMSLE gap | W5 | TimesFM-3 + promo (corrected) | LightGBM | -0.0021 [-0.0112, 0.0070] | tie |
| wRMSLE gap | W6 | TimesFM-3 + promo (corrected) | ADL | -0.0174 [-0.0245, -0.0104] | first better |
| wRMSLE gap | W5 | TimesFM-3 + promo (corrected) | ADL | -0.0225 [-0.0301, -0.0145] | first better |
| wRMSLE gap | W6 | TimesFM-3 + promo | ADL | -0.0105 [-0.0179, -0.0033] | first better |
| wRMSLE gap | W5 | TimesFM-3 + promo | ADL | -0.0137 [-0.0214, -0.0056] | first better |
| wRMSLE gap | W6 | LightGBM | ADL | -0.0149 [-0.0217, -0.0081] | first better |
| wRMSLE gap | W5 | LightGBM | ADL | -0.0204 [-0.0289, -0.0113] | first better |
| wRMSLE gap | W6 | TimesFM-3 + promo | LightGBM | 0.0044 [-0.0012, 0.0100] | tie |
| wRMSLE gap | W5 | TimesFM-3 + promo | LightGBM | 0.0066 [-0.0027, 0.0161] | tie |
| wRMSLE gap | W6 | Chronos-2 + promo | TimesFM-3 + promo | 0.0234 [0.0156, 0.0316] | second better |
| wRMSLE gap | W5 | Chronos-2 + promo | TimesFM-3 + promo | 0.0298 [0.0207, 0.0399] | second better |
| cost % gap | W6 | TimesFM-2.5 (corrected) | LightGBM | -22% [-31%, -14%] | first better |
| cost % gap | W6 | TimesFM-3 + promo (corrected) | LightGBM | -21% [-31%, -11%] | first better |
| cost % gap | W6 | TimesFM-3 + promo (corrected) | TSB | -14% [-22%, -7%] | first better |
| cost % gap | W6 | TimesFM-3 + promo (corrected) | ADL | -23% [-32%, -15%] | first better |
| cost % gap | W6 | TimesFM-3 + promo | LightGBM | -18% [-28%, -6%] | first better |
| cost % gap | W6 | Hybrid | TimesFM-3 + promo | +20% [+12%, +31%] | second better |