"""JSON-safe value helpers — NaN/Inf/pandas missing → geçerli JSON."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping

import pandas as pd

TEXT_FIELDS = frozenset({
    "allergens",
    "tags",
    "category",
    "name",
    "item_type",
    "description",
    "stock_status",
    "diet_preference",
    "allergies",
    "liked_categories",
    "disliked_categories",
    "alcohol_preference",
    "activity_level",
    "goal",
    "price_sensitivity",
    "calorie_mode",
    "recommendation_mode",
    "user_id",
    "age_range",
    "gender",
    "reason",
    "reason_text",
    "algorithm",
    "algorithm_label",
    "mode",
    "scenario",
    "scenario_label",
    "menu_mode",
    "combination_scenario",
    "restaurant_name",
    "detail",
    "meta",
    "title",
    "status",
    "summary",
})


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def sanitize_scalar(value: Any, field: str = "") -> Any:
    if is_missing(value):
        return "" if field in TEXT_FIELDS else 0

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return sanitize_scalar(value.item(), field)

    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "" if field in TEXT_FIELDS else 0

    return value


def sanitize_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {str(key): sanitize_scalar(val, str(key)) for key, val in record.items()}


def sanitize_records(records: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [sanitize_record(row) for row in records]


def dataframe_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return sanitize_records(df.to_dict(orient="records"))


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert payloads to strict JSON-safe values."""
    if isinstance(obj, Mapping):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, str):
        return obj
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int) and not isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if is_missing(obj):
        return None
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        return sanitize_for_json(obj.item())
    return obj
