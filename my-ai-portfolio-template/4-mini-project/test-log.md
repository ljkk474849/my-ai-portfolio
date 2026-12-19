# Test log

Tests are written in `tests/test_sales_analyst.py`. They have **not been run**;
the user requested that test execution be left to them. No pass/fail results are
claimed yet. Run them locally with:

```powershell
python -m unittest discover -s tests -v
```

## Planned test inputs

| # | Input / behavior | Expected result | Status |
|---|---|---|---|
| 1 | Valid sales CSV containing an extra salesperson field | Revenue is computed; extra field is dropped | Not run |
| 2 | Empty CSV / no rows | Clear validation error | Not run |
| 3 | CSV missing `unit_price` | Clear required-column error | Not run |
| 4 | Invalid `order_date` value | Clear validation error | Not run |
| 5 | Group revenue by region, highest first | Correct pandas totals and order | Not run |
| 6 | Filter `region` using a different letter case | Matching rows are included | Not run |
| 7 | Ask for March without a year | March rows across years are included | Not run |
| 8 | Ask for March 2025 | Only rows in March 2025 are included | Not run |
| 9 | Ask for the top region in March | Region revenue is grouped, filtered, and ranked correctly | Not run |
| 10 | Filter by January by name | January is treated as a month name, not a year-month | Not run |
| 11 | Ask for distinct order count with duplicate order lines | Each order ID is counted once | Not run |
| 12 | Ask for average order value with a multi-line order | Lines are summed per order before averaging | Not run |
| 13 | Ask about a future month | Honest not-available response; no fabricated zero result | Not run |
| 14 | Ask for a missing column such as `customer_name` | Query plan is marked unavailable | Not run |
| 15 | Model returns malformed JSON | Invalid AI output is surfaced clearly | Not run |
| 16 | Model requests an excessive result limit | Plan is rejected | Not run |
| 17 | Model returns an explicit unavailable plan | The not-available reason is preserved | Not run |

## Prompt change and re-test

One prompt change was made: questions such as "top region" now explicitly map
the named dimension to `group_by`, preserving any requested time filter. A
baseline-versus-revised re-test was **not run**, as requested, so whether this
change helped is currently **unknown**.

## Manual spreadsheet cross-check

The required five-answer spreadsheet cross-check has **not been performed**.
Record the five questions, pandas result, spreadsheet result, and pass/fail here
after independently checking them. Do not use real personal or confidential
data during testing.
