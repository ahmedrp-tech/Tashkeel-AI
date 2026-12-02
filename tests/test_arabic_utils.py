from src.preprocessing.arabic_utils import (
    remove_diacritics,
    has_diacritics,
    validate_base_letters,
    count_diacritics,
)


def test_remove_diacritics():
    assert remove_diacritics("ذَهَبَ") == "ذهب"


def test_has_diacritics():
    assert has_diacritics("ذَهَبَ")
    assert not has_diacritics("ذهب")


def test_valid_base_letters():
    assert validate_base_letters(
        "ذهب الطالب",
        "ذَهَبَ الطَّالِبُ"
    )


def test_invalid_base_letters():
    assert not validate_base_letters(
        "ذهب الطالب",
        "ذَهَبَ التِّلْمِيذُ"
    )


def test_count_diacritics():
    assert count_diacritics("ذَهَبَ") == 3


def test_preserve_hamza():
    assert remove_diacritics("أَحْمَدُ") == "أحمد"


def test_preserve_punctuation():
    assert remove_diacritics("ذَهَبَ، ثُمَّ عَادَ.") == "ذهب، ثم عاد."