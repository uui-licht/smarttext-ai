import pytest

from src import language_id as L

needs_ft = pytest.mark.skipif(not L.FASTTEXT_PATH.exists(), reason="models/lid.176.ftz not downloaded")
needs_ru = pytest.mark.skipif(not L.RU_LAYER_PATH.exists(), reason="run notebooks/train_lang_id.py first")


def test_script_profile():
    assert L.main_script("Hello world") == "Latin"
    assert L.main_script("یہ اردو ہے") == "Arabic"
    assert L.main_script("नमस्ते दुनिया") == "Devanagari"
    assert L.script_profile("123 !!") == {}


def test_split_segments_handles_urdu_full_stop():
    segs = L.split_segments("پہلا جملہ ہے۔ دوسرا جملہ؟ Third one. Fourth")
    assert segs == ["پہلا جملہ ہے۔", "دوسرا جملہ؟", "Third one.", "Fourth"]


def test_mask_names_drops_capitalised_words():
    assert L.mask_names("The weather in Karachi was hot.") == "The weather in was hot."
    assert L.mask_names("Lahore is famous. Imran Khan spoke.") == "Lahore is famous. Imran spoke."


def test_letter_rule():
    assert L.letter_rule("ڪراچي سنڌ جو شهر آهي", "ar") == "sd"
    assert L.letter_rule("زه په کابل کې ژوند کوم او ښار ښکلی دی", "fa") == "ps"
    assert L.letter_rule("یہ اردو ہے", "ur") is None          # no Sindhi/Pashto letters
    assert L.letter_rule("ڪراچي", "en") is None                # only overrules Arabic-script answers


def test_language_names():
    assert L.language_name("sd") == "Sindhi"
    assert L.language_name("ur") == "Urdu"
    assert L.language_name(L.ROMAN_URDU) == "Roman Urdu"


@pytest.fixture(scope="module")
def det():
    return L.LanguageDetector()


@needs_ft
@pytest.mark.parametrize("text,code", [
    ("The committee will publish its final report next month.", "en"),
    ("پاکستان ایک خوبصورت ملک ہے اور لاہور اپنے کھانوں کے لیے مشہور ہے۔", "ur"),
    ("سنڌ پاڪستان جو هڪ صوبو آهي ۽ ڪراچي سنڌ جو سڀ کان وڏو شهر آهي.", "sd"),
    ("La réunion aura lieu demain matin à la mairie.", "fr"),
])
def test_detect_script_languages(det, text, code):
    d = det.detect(text)
    assert d["code"] == code
    assert 0 < d["confidence"] <= 1 and d["top"][0]["code"] == code


@needs_ft
@needs_ru
def test_roman_urdu_layer(det):
    d = det.detect("Ye phone bohat acha hai lekin delivery bohot late thi")
    assert d["code"] == L.ROMAN_URDU and d["method"] == "Roman Urdu layer"
    assert det.detect("This phone is very good but the delivery was late.")["code"] == "en"
    # English that names Pakistani places must stay English (v1 of the layer got this wrong)
    assert det.detect("The weather in Karachi was very hot today.")["code"] == "en"


@needs_ft
def test_empty_and_numeric_input(det):
    assert det.detect("12345 !!!")["code"] == L.UNDETERMINED


@needs_ft
def test_sentence_mix(det):
    mix = det.detect_sentences(L.split_segments(
        "The weather in Karachi was very hot today. پاکستان نے آخری اوور میں میچ جیت لیا۔"))
    assert set(mix["shares"]) == {"en", "ur"} and mix["mixed"]
    assert abs(sum(mix["shares"].values()) - 1) < 1e-6
