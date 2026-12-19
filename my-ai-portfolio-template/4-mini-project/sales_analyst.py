"""Safe pandas query planning and execution helpers for the sales app."""

from __future__ import annotations

import calendar
import json
import math
from collections.abc import Mapping
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = (
    "order_id",
    "order_date",
    "region",
    "product_category",
    "units",
    "unit_price",
)
GROUP_COLUMNS = {"region", "product_category", "month"}
METRICS = {"revenue", "units", "orders", "average_order_value"}
PLAN_KEYS = {"status", "reason", "metric", "group_by", "filters", "sort", "limit"}
FILTER_KEYS = {"column", "operator", "value"}


class DataValidationError(ValueError):
    """Raised when an uploaded CSV cannot safely be used."""


class InvalidPlanError(ValueError):
    """Raised when a model response is not a supported query plan."""


def prepare_sales_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a CSV dataframe, retain supported fields, and calculate revenue."""
    if frame.empty:
        raise DataValidationError("The CSV is empty or has no data rows.")

    normalized_headers = [str(column).strip() for column in frame.columns]
    if len(set(normalized_headers)) != len(normalized_headers):
        raise DataValidationError("The CSV contains duplicate column names.")
    frame = frame.copy()
    frame.columns = normalized_headers
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataValidationError(
            "The CSV is missing required columns: " + ", ".join(missing) + "."
        )

    # Ignore all extra fields; this also keeps optional personal data out of the app.
    sales = frame.loc[:, list(REQUIRED_COLUMNS)].copy()
    sales["order_id"] = sales["order_id"].astype("string").str.strip()
    sales["region"] = sales["region"].astype("string").str.strip()
    sales["product_category"] = (
        sales["product_category"].astype("string").str.strip()
    )
    sales["order_date"] = pd.to_datetime(sales["order_date"], errors="coerce")
    sales["units"] = pd.to_numeric(sales["units"], errors="coerce")
    sales["unit_price"] = pd.to_numeric(sales["unit_price"], errors="coerce")

    required_values = [
        "order_id",
        "order_date",
        "region",
        "product_category",
        "units",
        "unit_price",
    ]
    invalid_columns = [
        column
        for column in required_values
        if sales[column].isna().any()
        or (
            sales[column].dtype == "string"
            and sales[column].str.len().eq(0).any()
        )
    ]
    if invalid_columns:
        raise DataValidationError(
            "The CSV has blank or invalid values in: "
            + ", ".join(invalid_columns)
            + "."
        )
    if not sales["units"].map(math.isfinite).all():
        raise DataValidationError("The units column must contain finite numbers.")
    if not sales["unit_price"].map(math.isfinite).all():
        raise DataValidationError(
            "The unit_price column must contain finite numbers."
        )
    if sales["units"].lt(0).any() or sales["unit_price"].lt(0).any():
        raise DataValidationError(
            "Units and unit_price must be zero or greater."
        )

    sales["revenue"] = sales["units"] * sales["unit_price"]
    return sales


def _unavailable_plan(reason: str) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "metric": None,
        "group_by": [],
        "filters": [],
        "sort": None,
        "limit": None,
    }


def parse_query_plan(response: str) -> dict[str, Any]:
    """Parse and strictly validate a JSON query plan from the model."""
    try:
        plan = json.loads(response)
    except json.JSONDecodeError as error:
        raise InvalidPlanError("The model did not return valid JSON.") from error
    if not isinstance(plan, Mapping) or set(plan) != PLAN_KEYS:
        raise InvalidPlanError("The model returned an unexpected query-plan shape.")
    if plan["status"] == "unavailable":
        reason = plan["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise InvalidPlanError("An unavailable plan must include a reason.")
        return _unavailable_plan(reason.strip())
    if plan["status"] != "ready":
        raise InvalidPlanError("The query-plan status must be ready or unavailable.")

    if plan["reason"] is not None:
        raise InvalidPlanError("A ready plan must have a null reason.")
    metric = plan["metric"]
    if not isinstance(metric, str):
        raise InvalidPlanError("The metric must be a string or null.")
    if metric not in METRICS:
        return _unavailable_plan("That metric is not available for this dataset.")

    group_by = plan["group_by"]
    if (
        not isinstance(group_by, list)
        or len(group_by) > 2
        or any(not isinstance(column, str) for column in group_by)
    ):
        raise InvalidPlanError("The group_by field has an invalid shape.")
    if len(set(group_by)) != len(group_by):
        raise InvalidPlanError("The group_by field contains duplicates.")
    unsupported_groups = [column for column in group_by if column not in GROUP_COLUMNS]
    if unsupported_groups:
        return _unavailable_plan(
            f"The column '{unsupported_groups[0]}' is not available for this analysis."
        )

    filters = plan["filters"]
    if not isinstance(filters, list):
        raise InvalidPlanError("The filters field must be a JSON array.")
    validated_filters = []
    for condition in filters:
        if (
            not isinstance(condition, Mapping)
            or set(condition) != FILTER_KEYS
        ):
            raise InvalidPlanError("A filter has an unexpected shape.")
        column, operator, value = (
            condition["column"],
            condition["operator"],
            condition["value"],
        )
        if not isinstance(column, str):
            raise InvalidPlanError("A filter column must be a string.")
        if not isinstance(operator, str):
            raise InvalidPlanError("A filter operator must be a string.")
        if column not in {
            "region",
            "product_category",
            "units",
            "unit_price",
            "revenue",
            "order_date",
        }:
            return _unavailable_plan(
                f"The column '{column}' is not available for this analysis."
            )
        if column in {"region", "product_category"}:
            allowed_operators = {"eq", "in"}
            valid_value = (
                isinstance(value, str)
                if operator == "eq"
                else isinstance(value, list)
                and bool(value)
                and all(isinstance(item, str) for item in value)
            )
        elif column in {"units", "unit_price", "revenue"}:
            allowed_operators = {"eq", "gte", "lte", "between"}
            valid_value = _valid_numeric_filter_value(operator, value)
        elif column == "order_date":
            allowed_operators = {"eq", "gte", "lte", "between", "month"}
            valid_value = _valid_date_filter_value(operator, value)
        else:
            return _unavailable_plan(
                f"The column '{column}' is not available for this analysis."
            )
        if operator not in allowed_operators or not valid_value:
            raise InvalidPlanError(
                f"The filter for '{column}' uses an unsupported operator or value."
            )
        validated_filters.append(
            {"column": column, "operator": operator, "value": value}
        )

    sort = plan["sort"]
    if sort is not None:
        if isinstance(sort, Mapping):
            sort_column = sort.get("column")
            if (
                isinstance(sort_column, str)
                and sort_column not in {"metric", *group_by}
            ):
                return _unavailable_plan(
                    f"The column '{sort_column}' is not available for this analysis."
                )
        if (
            not isinstance(sort, Mapping)
            or set(sort) != {"column", "direction"}
            or not isinstance(sort["column"], str)
            or not isinstance(sort["direction"], str)
            or sort["direction"] not in {"asc", "desc"}
        ):
            raise InvalidPlanError("The sort field is not supported.")
        sort = dict(sort)

    limit = plan["limit"]
    if limit is not None and (
        not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 20
    ):
        raise InvalidPlanError("The result limit must be between 1 and 20.")

    return {
        "status": "ready",
        "reason": None,
        "metric": metric,
        "group_by": list(group_by),
        "filters": validated_filters,
        "sort": sort,
        "limit": limit,
    }


def _valid_numeric_filter_value(operator: str, value: Any) -> bool:
    values = value if operator == "between" and isinstance(value, list) else [value]
    if operator == "between" and len(values) != 2:
        return False
    return all(
        isinstance(item, (int, float))
        and not isinstance(item, bool)
        and math.isfinite(item)
        for item in values
    )


def _valid_date_filter_value(operator: str, value: Any) -> bool:
    if operator == "between":
        return (
            isinstance(value, list)
            and len(value) == 2
            and all(_is_iso_date(item) for item in value)
        )
    if operator == "month":
        if not isinstance(value, str):
            return False
        if _is_year_month(value):
            return _is_month(value)
        month_number = _month_number(value)
        return month_number is not None
    return _is_iso_date(value)


def _is_iso_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        pd.Timestamp(value)
    except (TypeError, ValueError):
        return False
    return True


def _is_month(value: str) -> bool:
    if not _is_year_month(value):
        return False
    try:
        pd.Period(value, freq="M")
    except (TypeError, ValueError):
        return False
    return True


def _is_year_month(value: str) -> bool:
    return (
        len(value) == 7
        and value[4] == "-"
        and value[:4].isdigit()
        and value[5:].isdigit()
    )


def _month_number(value: str) -> int | None:
    normalized = value.strip().casefold()
    for month_number in range(1, 13):
        if normalized in {
            calendar.month_name[month_number].casefold(),
            calendar.month_abbr[month_number].casefold(),
            str(month_number),
            f"{month_number:02}",
        }:
            return month_number
    return None


def _apply_filter(frame: pd.DataFrame, condition: Mapping[str, Any]) -> pd.DataFrame:
    column = condition["column"]
    operator = condition["operator"]
    value = condition["value"]

    if column in {"region", "product_category"}:
        series = frame[column].str.casefold()
        if operator == "eq":
            return frame.loc[series.eq(value.casefold())]
        accepted = {item.casefold() for item in value}
        return frame.loc[series.isin(accepted)]

    if column == "order_date" and operator == "month":
        if _is_year_month(value):
            return frame.loc[frame["order_date"].dt.strftime("%Y-%m").eq(value)]
        return frame.loc[
            frame["order_date"].dt.month.eq(_month_number(value))
        ]

    series = frame[column]
    if column == "order_date":
        series = series.dt.normalize()
        if operator == "between":
            lower, upper = (pd.Timestamp(item) for item in value)
            return frame.loc[series.between(lower, upper)]
        value = pd.Timestamp(value).normalize()
    if operator == "eq":
        return frame.loc[series.eq(value)]
    if operator == "gte":
        return frame.loc[series.ge(value)]
    if operator == "lte":
        return frame.loc[series.le(value)]
    lower, upper = value
    if column == "order_date":
        lower, upper = pd.Timestamp(lower), pd.Timestamp(upper)
    return frame.loc[series.between(lower, upper)]


def _metric_value(frame: pd.DataFrame, metric: str) -> float | int:
    if metric == "revenue":
        return float(frame["revenue"].sum())
    if metric == "units":
        return float(frame["units"].sum())
    if metric == "orders":
        return int(frame["order_id"].nunique())
    order_revenue = frame.groupby("order_id", dropna=False)["revenue"].sum()
    return float(order_revenue.mean())


def execute_query(
    sales: pd.DataFrame, plan: Mapping[str, Any]
) -> tuple[pd.DataFrame, int]:
    """Apply a validated query plan using pandas only."""
    if plan["status"] != "ready":
        raise InvalidPlanError("Only ready plans can be executed.")

    filtered = sales.copy()
    for condition in plan["filters"]:
        filtered = _apply_filter(filtered, condition)
    matched_rows = len(filtered)
    metric = plan["metric"]
    group_by = plan["group_by"]

    if not matched_rows:
        columns = [*group_by, "value"] if group_by else ["metric", "value"]
        return pd.DataFrame(columns=columns), 0

    if group_by:
        grouped_frame = filtered.copy()
        if "month" in group_by:
            grouped_frame["month"] = grouped_frame["order_date"].dt.strftime("%Y-%m")
        if metric == "revenue":
            result = grouped_frame.groupby(
                group_by, dropna=False, as_index=False
            )["revenue"].sum().rename(columns={"revenue": "value"})
        elif metric == "units":
            result = grouped_frame.groupby(
                group_by, dropna=False, as_index=False
            )["units"].sum().rename(columns={"units": "value"})
        elif metric == "orders":
            result = (
                grouped_frame.groupby(group_by, dropna=False)["order_id"]
                .nunique()
                .rename("value")
                .reset_index()
            )
        else:
            per_order = (
                grouped_frame.groupby(
                    [*group_by, "order_id"], dropna=False
                )["revenue"]
                .sum()
                .rename("order_revenue")
                .reset_index()
            )
            result = (
                per_order.groupby(group_by, dropna=False)["order_revenue"]
                .mean()
                .rename("value")
                .reset_index()
            )
        sort = plan["sort"]
        if sort is not None:
            sort_column = "value" if sort["column"] == "metric" else sort["column"]
            result = result.sort_values(
                sort_column, ascending=sort["direction"] == "asc"
            )
        if plan["limit"] is not None:
            result = result.head(plan["limit"])
        return result.reset_index(drop=True), matched_rows

    value = _metric_value(filtered, metric) if matched_rows else 0
    return pd.DataFrame([{"metric": metric, "value": value}]), matched_rows


def format_plan_for_prompt(question: str, date_min: str, date_max: str) -> str:
    """Create the compact planner input without including any transaction rows."""
    return json.dumps(
        {
            "question": question,
            "available_columns": [
                "order_id",
                "order_date",
                "region",
                "product_category",
                "units",
                "unit_price",
                "revenue (computed as units * unit_price)",
            ],
            "available_date_range": {"min": date_min, "max": date_max},
            "supported_metrics": sorted(METRICS),
            "supported_group_by": sorted(GROUP_COLUMNS),
            "note": "The date range is descriptive only; include a filter if asked.",
        },
        ensure_ascii=True,
    )
