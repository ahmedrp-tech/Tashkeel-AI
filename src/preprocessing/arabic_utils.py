import re

# Standard Arabic diacritics used in the benchmark
ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652]")


def remove_diacritics(text: str) -> str:
    """Remove diacritics without changing base letters."""
    return ARABIC_DIACRITICS.sub("", text)


def has_diacritics(text: str) -> bool:
    """Check whether the text contains diacritics."""
    return bool(ARABIC_DIACRITICS.search(text))


def validate_base_letters(
    original: str,
    generated: str
) -> bool:
    """Ensure that no original letters were changed."""
    return (
        remove_diacritics(original)
        == remove_diacritics(generated)
    )


def count_diacritics(text: str) -> int:
    """Count Arabic diacritic marks."""
    return len(ARABIC_DIACRITICS.findall(text))