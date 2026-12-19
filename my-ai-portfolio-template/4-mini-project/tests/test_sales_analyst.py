import json
import unittest

import pandas as pd

from sales_analyst import (
    DataValidationError,
    InvalidPlanError,
    execute_query,
    parse_query_plan,
    prepare_sales_data,
)


def source_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["O1", "2025-03-03", "North", "Books", 2, 10, "sample name"],
            ["O2", "2026-03-12", "South", "Books", 3, 20, "sample name"],
            ["O3", "2025-04-04", "North", "Games", 1, 30, "sample name"],
            ["O4", "2026-03-13", "North", "Games", 1, 40, "sample name"],
            ["O4", "2026-03-13", "North", "Games", 2, 5, "sample name"],
            ["O5", "2026-01-05", "East", "Books", 4, 25, "sample name"],
        ],
        columns=[
            "order_id",
            "order_date",
            "region",
            "product_category",
            "units",
            "unit_price",
            "salesperson",
        ],
    )


def ready_plan(
    metric: str = "revenue",
    group_by: list[str] | None = None,
    filters: list[dict[str, object]] | None = None,
    sort: dict[str, str] | None = None,
    limit: int | None = None,
) -> dict[str, object]:
    return {
        "status": "ready",
        "reason": None,
        "metric": metric,
        "group_by": group_by or [],
        "filters": filters or [],
        "sort": sort,
        "limit": limit,
    }


class PrepareSalesDataTests(unittest.TestCase):
    def test_computes_revenue_and_drops_extra_personal_fields(self) -> None:
        sales = prepare_sales_data(source_rows())
        self.assertEqual(list(sales.columns), [
            "order_id",
            "order_date",
            "region",
            "product_category",
            "units",
            "unit_price",
            "revenue",
        ])
        self.assertEqual(sales["revenue"].sum(), 260)

    def test_rejects_empty_csv_data(self) -> None:
        with self.assertRaisesRegex(DataValidationError, "empty"):
            prepare_sales_data(pd.DataFrame())

    def test_rejects_missing_required_column(self) -> None:
        with self.assertRaisesRegex(DataValidationError, "unit_price"):
            prepare_sales_data(source_rows().drop(columns=["unit_price"]))

    def test_rejects_invalid_date(self) -> None:
        rows = source_rows()
        rows.loc[0, "order_date"] = "not-a-date"
        with self.assertRaisesRegex(DataValidationError, "order_date"):
            prepare_sales_data(rows)


class QueryExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sales = prepare_sales_data(source_rows())

    def test_groups_and_sorts_region_revenue(self) -> None:
        result, matched = execute_query(
            self.sales,
            ready_plan(
                group_by=["region"],
                sort={"column": "metric", "direction": "desc"},
                limit=2,
            ),
        )
        self.assertEqual(matched, 6)
        self.assertEqual(result.iloc[0]["region"], "North")
        self.assertEqual(result.iloc[0]["value"], 100)

    def test_case_insensitive_region_filter(self) -> None:
        result, matched = execute_query(
            self.sales,
            ready_plan(
                group_by=["region"],
                filters=[{"column": "region", "operator": "eq", "value": "north"}],
            ),
        )
        self.assertEqual(matched, 3)
        self.assertEqual(result["value"].sum(), 100)

    def test_month_name_matches_that_month_across_years(self) -> None:
        result, matched = execute_query(
            self.sales,
            ready_plan(
                group_by=["region"],
                filters=[
                    {"column": "order_date", "operator": "month", "value": "March"}
                ],
            ),
        )
        self.assertEqual(matched, 4)
        self.assertEqual(result["value"].sum(), 130)

    def test_top_region_in_march_uses_region_revenue(self) -> None:
        result, matched = execute_query(
            self.sales,
            ready_plan(
                group_by=["region"],
                filters=[
                    {"column": "order_date", "operator": "month", "value": "March"}
                ],
                sort={"column": "metric", "direction": "desc"},
                limit=10,
            ),
        )
        self.assertEqual(matched, 4)
        self.assertEqual(result.iloc[0]["region"], "North")
        self.assertEqual(result.iloc[0]["value"], 70)

    def test_year_month_filter_only_matches_that_month_and_year(self) -> None:
        _, matched = execute_query(
            self.sales,
            ready_plan(
                filters=[
                    {"column": "order_date", "operator": "month", "value": "2025-03"}
                ]
            ),
        )
        self.assertEqual(matched, 1)

    def test_january_name_is_not_mistaken_for_a_year_month(self) -> None:
        _, matched = execute_query(
            self.sales,
            ready_plan(
                filters=[
                    {"column": "order_date", "operator": "month", "value": "January"}
                ]
            ),
        )
        self.assertEqual(matched, 1)

    def test_order_count_is_distinct_order_ids(self) -> None:
        result, matched = execute_query(self.sales, ready_plan(metric="orders"))
        self.assertEqual(matched, 6)
        self.assertEqual(result.iloc[0]["value"], 5)

    def test_average_order_value_aggregates_lines_before_averaging(self) -> None:
        result, _ = execute_query(
            self.sales, ready_plan(metric="average_order_value")
        )
        self.assertEqual(result.iloc[0]["value"], 52)

    def test_future_month_is_an_empty_not_available_result(self) -> None:
        result, matched = execute_query(
            self.sales,
            ready_plan(
                filters=[
                    {"column": "order_date", "operator": "month", "value": "2027-03"}
                ]
            ),
        )
        self.assertEqual(matched, 0)
        self.assertTrue(result.empty)


class QueryPlanValidationTests(unittest.TestCase):
    def test_unsupported_column_becomes_unavailable(self) -> None:
        plan = ready_plan(
            group_by=["customer_name"],
        )
        parsed = parse_query_plan(json.dumps(plan))
        self.assertEqual(parsed["status"], "unavailable")
        self.assertIn("customer_name", parsed["reason"])

    def test_rejects_malformed_model_json(self) -> None:
        with self.assertRaisesRegex(InvalidPlanError, "valid JSON"):
            parse_query_plan("{not json")

    def test_rejects_unsafe_result_limit(self) -> None:
        plan = ready_plan(limit=1000)
        with self.assertRaisesRegex(InvalidPlanError, "between 1 and 20"):
            parse_query_plan(json.dumps(plan))

    def test_unavailable_response_is_preserved_as_not_available(self) -> None:
        plan = {
            "status": "unavailable",
            "reason": "The requested field is not in the file.",
            "metric": None,
            "group_by": [],
            "filters": [],
            "sort": None,
            "limit": None,
        }
        parsed = parse_query_plan(json.dumps(plan))
        self.assertEqual(parsed["status"], "unavailable")
        self.assertEqual(parsed["reason"], plan["reason"])


if __name__ == "__main__":
    unittest.main()
