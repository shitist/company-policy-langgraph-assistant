from __future__ import annotations

from src.ui_i18n import (
    ANSWER_LANGUAGE_LABELS,
    CATEGORY_LABELS,
    PROVIDER_LABELS,
    ROLE_LABELS,
    SAMPLE_QUESTIONS,
    UI_FONT_STACKS,
    UI_LANGUAGE_NAMES,
    UI_TEXT,
)


def test_all_ui_languages_have_the_same_translation_keys() -> None:
    expected = set(UI_TEXT["en"])
    assert set(UI_LANGUAGE_NAMES) == {"en", "zh", "ja"}
    for language in UI_LANGUAGE_NAMES:
        assert set(UI_TEXT[language]) == expected


def test_all_localized_option_maps_have_matching_internal_values() -> None:
    for localized_values in (CATEGORY_LABELS, ROLE_LABELS, PROVIDER_LABELS, ANSWER_LANGUAGE_LABELS):
        expected = set(localized_values["en"])
        for language in UI_LANGUAGE_NAMES:
            assert set(localized_values[language]) == expected


def test_each_ui_language_has_its_own_sample_questions() -> None:
    for language in UI_LANGUAGE_NAMES:
        assert len(SAMPLE_QUESTIONS[language]) >= 5
        assert all(question.strip() for question in SAMPLE_QUESTIONS[language])


def test_ready_status_is_consistently_english() -> None:
    assert {UI_TEXT[language]["ready"] for language in UI_LANGUAGE_NAMES} == {"Ready"}


def test_chinese_and_japanese_use_language_specific_font_priority() -> None:
    assert UI_FONT_STACKS["zh"].index("Microsoft YaHei") < UI_FONT_STACKS["zh"].index("Noto Sans SC")
    assert "Microsoft YaHei" not in UI_FONT_STACKS["ja"]
    assert UI_FONT_STACKS["ja"].index("Yu Gothic UI") < UI_FONT_STACKS["ja"].index("Meiryo")
