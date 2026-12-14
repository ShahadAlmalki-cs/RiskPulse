"""Free-text numeric fields: unambiguous input is parsed, ambiguous input is refused."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import parse_number


@pytest.mark.parametrize(
    "text,expected",
    [
        ("12000", 12000),
        ("12,000", 12000),
        ("1,250,000.50", 1_250_000.5),
        ("12 000", 12000),
        ("12\u00a0000", 12000),  # non-breaking space
        ("12000.5", 12000.5),
        ("5.5", 5.5),
        ("0.500", 0.5),  # a leading zero cannot be a thousands group
        ("  30  ", 30),
        ("-1", -1),
        ("١٢٠٠٠", 12000),  # Arabic-Indic digits
        ("١٢٫٥", 12.5),  # Arabic decimal separator
        ("١٢٬٠٠٠", 12000),  # Arabic thousands separator
    ],
)
def test_unambiguous_numbers_are_parsed(text, expected):
    assert parse_number(text, "Amount") == expected


@pytest.mark.parametrize("text", ["5,5", "1,5", "12,00", "1,2345", "1.000,50", "1,000,0"])
def test_a_comma_that_is_not_a_thousands_separator_is_refused(text):
    with pytest.raises(ValueError, match="Amount has an unclear comma"):
        parse_number(text, "Amount")


@pytest.mark.parametrize("text", ["60.000", "5.000", "10.000"])
def test_a_lone_dot_group_is_refused_as_ambiguous(text):
    with pytest.raises(ValueError, match="Amount is ambiguous"):
        parse_number(text, "Amount")


@pytest.mark.parametrize("text", ["abc", "", "   ", "1.000.000", "0x10"])
def test_non_numbers_are_refused(text):
    with pytest.raises(ValueError, match="Amount must be a valid number"):
        parse_number(text, "Amount")


@pytest.mark.parametrize("text", ["nan", "inf", "-infinity"])
def test_non_finite_numbers_are_refused(text):
    with pytest.raises(ValueError, match="Amount must be a finite number"):
        parse_number(text, "Amount")
