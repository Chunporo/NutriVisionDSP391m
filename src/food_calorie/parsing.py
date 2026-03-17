import ast
import json

import numpy as np
import pandas as pd


def parse_json_like(value, default):
    if pd.isna(value):
        return default
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return default

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return default


def parse_nutritional_profile(profile_value):
    return parse_json_like(profile_value, default={})


def parse_list_field(field_value):
    if isinstance(field_value, str):
        # Preserve plain strings that are not JSON/list literals.
        candidate = field_value.strip()
        if candidate and candidate[0] not in "[{":
            return [field_value]

    parsed = parse_json_like(field_value, default=[])
    return parsed if isinstance(parsed, list) else [str(parsed)]


def parse_calories(profile_value):
    profile = parse_nutritional_profile(profile_value)
    if not isinstance(profile, dict):
        return np.nan
    return float(profile.get("calories_kcal", np.nan))
