"""Shared word-boundary matching and country/location resolution helpers."""

import re

from src.config import CITY_TO_COUNTRY, COUNTRY_ALIASES, CountryCode


def mentions(text: str, term: str) -> bool:
    """Return True if term appears in text on whole-word boundaries."""
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text.lower()) is not None


def resolve_country_from_text(text: str) -> CountryCode | None:
    """Resolve a country code from explicit '(xx)', city, or country alias."""
    match = re.search(r"\((in|us|gb)\)", text.lower())
    if match:
        return match.group(1)  # type: ignore[return-value]
    for city, code in CITY_TO_COUNTRY.items():
        if mentions(text, city):
            return code
    for alias, code in COUNTRY_ALIASES.items():
        if mentions(text, alias):
            return code
    return None
