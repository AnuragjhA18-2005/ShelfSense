# ShelfSense Phase 0 EDA Summary (2026-12-20)

## FreshRetailNet-50K (train only) - all 7 gates PASS
- Panel grid: 4,500,000 rows, 50,000 series, 2024-03-28 to 2024-06-25 (90 days), 0 duplicate keys, 0 nulls.
- hours_sale / hours_stock_status length 24 on every row; stock values exactly {0,1}.
- Stockout sign: 100% match -> stockout_flag_value = 1 (1 means stockout).
- sum(hours_sale) vs sale_amount: max diff 1.42e-14 (float rounding only).
- Sales in flagged stockout hours: 2.5131% of volume (labels carry mid-hour noise; Phase 1 recovery handles it).
- discount is a price multiplier (1.0 = no discount). 16,039 rows exactly 0.0 = placeholder regime (keep rows, add placeholder flag); 34 rows above 1.0 (clip to 1.0).
- Decision: discount_is_planned = false. Target-day discount is ORACLE-only; LEGAL headline uses lagged discount history.
- psd (mean sale_amount over 90 days, rounded to 6 decimals before thresholds): High >=1: 13,546; Low: 36,454; bins <0.5: 13,143, 0.5-1: 23,311, 1-2: 9,316, 2-5: 3,753, >=5: 477.
- Stockout rows (stock_hour6_22_cnt > 0): 44.2668%. Mean psd 0.9324 in-stock vs 1.0819 stockout -> Phase 1 masking must be psd-stratified.

## Favorita - all 4 gates PASS
- train.csv: 3,000,888 rows, 54 stores x 33 families, 2013-01-01 to 2017-08-15; missing dates are the four Dec 25s.
- 7,330 zero-sales store-days = 6,729 pre-opening + 601 true closures (196 on Jan 1). Start each store series at opening.
- 118 store-days have sales but no transactions row -> flag missing transactions in Phase 5.
- PRODUCE recording break ~434x; full scale continuous from 2015-06 -> Phase 5 PRODUCE start 2015-06-01.
- DAIRY/POULTRY level shift Nov 2013 (2014-01-01 history sensitivity sidesteps it).
- Earthquake elevation 2016-04-17 to 2016-04-24 -> earthquake window 2016-04-16 to 2016-04-24.
- holidays_events 350 rows, transferred 12 = type Transfer 12. oil 43 missing prices, all weekdays; cut oil at forecast origin in Phase 5. onpromotion >0 on 20.37% of rows.

## Instacart - both gates PASS
- orders 3,421,083; users 206,209; prior 3,214,874 / train 131,209 / test 75,000.
- days_since_prior_order nulls exactly 206,209, all with order_number == 1.
- Capped-30 gaps: 11.4879% of non-null -> summed days-since-last-bought is a lower bound.
- 40.1406% of train items never in the user's prior -> history-only recall ceiling 59.86%.
- 1,258 products missing aisle and department (same products; flag once).

## FoodKeeper - gate PASS
- Product sheet 661 rows x 38 columns; 9 storage regimes; 3 text Min values in Refrigerate_After_Thawing (coerce, do not crash).
- 586/661 products have numeric shelf life in the unopened core regimes; 15 have no numeric Min in any regime.
- Metric counts (6 unopened regimes): Months 509, Days 251, Years 120, Weeks 113, Not Recommended 60, Package use-by date 35, Indefinitely 12, When Ripe 12, Hours 4.
- 34 products are numeric only after opening/thawing -> must not become unopened shelf life.

## Eval lock
- Metadata-only footer: eval 350,000 rows, 19 columns, names match train. No eval data rows read.
- pytest tests/test_eval_lock.py: 2 passed.

## Splits
- splits_manifest.json saved to Drive reports/ (seed 42). Holdout: 180 stores / 718 seen, 10,069 holdout series, largest-remainder allocation over city x volume-quartile strata. Track C: 91,846 / 19,681 / 19,682 users, zero overlaps.
