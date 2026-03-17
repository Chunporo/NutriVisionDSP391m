import math

from food_calorie.parsing import parse_calories, parse_list_field, parse_nutritional_profile


def test_parse_nutritional_profile_json_string():
    raw = '{"calories_kcal": 420, "protein_g": 20}'
    parsed = parse_nutritional_profile(raw)
    assert parsed["calories_kcal"] == 420
    assert parsed["protein_g"] == 20


def test_parse_nutritional_profile_python_literal_string():
    raw = "{'calories_kcal': 350, 'fat_g': 12}"
    parsed = parse_nutritional_profile(raw)
    assert parsed["calories_kcal"] == 350
    assert parsed["fat_g"] == 12


def test_parse_list_field_accepts_text_list():
    raw = '["rice", "egg"]'
    parsed = parse_list_field(raw)
    assert parsed == ["rice", "egg"]


def test_parse_list_field_fallback_scalar_to_list():
    parsed = parse_list_field("single-item")
    assert parsed == ["single-item"]


def test_parse_calories_missing_returns_nan():
    value = parse_calories("{}")
    assert math.isnan(value)
