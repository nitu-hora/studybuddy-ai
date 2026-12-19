from src.ingest.parse_docs import split_long_text


def test_empty_document():
    assert split_long_text("", 500) == []


def test_one_word():
    assert split_long_text("hello", 500) == ["hello"]


def test_unicode_is_preserved():
    text = "नमस्ते दुनिया। यह एक परीक्षा है।"
    assert split_long_text(text, 500) == [text]


def test_duplicate_sentences_are_both_kept():
    assert split_long_text("Same line. Same line.", 12) == ["Same line.", "Same line."]


def test_normal_text_splits_on_sentence_end():
    assert split_long_text("First sentence. Second sentence.", 20) == [
        "First sentence.",
        "Second sentence.",
    ]