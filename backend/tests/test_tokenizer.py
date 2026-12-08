"""Automated tests for RegexTokenizer and dataset splitting."""

from pathlib import Path
from app.core.dataset import SlidingWindowDataset, deterministic_split_text
from app.core.tokenizer import BOS_TOKEN, EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, RegexTokenizer


def test_special_tokens_and_vocabulary_build():
    tok = RegexTokenizer(lowercase=True)
    corpus = "Hello world! Hello Transformer."
    tok.build_vocabulary(corpus)

    assert tok.token_to_id[PAD_TOKEN] == 0
    assert tok.token_to_id[UNK_TOKEN] == 1
    assert tok.token_to_id[BOS_TOKEN] == 2
    assert tok.token_to_id[EOS_TOKEN] == 3
    assert "hello" in tok.token_to_id
    assert "!" in tok.token_to_id
    assert "." in tok.token_to_id


def test_encode_decode_and_unknown_words():
    tok = RegexTokenizer(lowercase=True)
    tok.build_vocabulary("the cat sat on the mat.")

    ids = tok.encode("The dog sat!", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    # 'dog' and '!' are out of vocabulary
    assert ids.count(tok.unk_id) == 2

    decoded_skip = tok.decode(ids, skip_special_tokens=True)
    assert "the" in decoded_skip
    assert "sat" in decoded_skip
    assert "<bos>" not in decoded_skip

    decoded_keep = tok.decode(ids, skip_special_tokens=False)
    assert "<unk>" in decoded_keep


def test_vocabulary_persistence(tmp_path: Path):
    tok = RegexTokenizer(lowercase=False)
    tok.build_vocabulary("Alpha Beta alpha.")
    vocab_file = tmp_path / "vocabulary.json"
    tok.save_vocabulary(vocab_file)

    loaded = RegexTokenizer.load_vocabulary(vocab_file)
    assert loaded.lowercase is False
    assert loaded.token_to_id == tok.token_to_id
    assert loaded.encode("Alpha alpha") == tok.encode("Alpha alpha")


def test_sliding_window_shift_and_deterministic_split():
    text = "\n".join([f"Sentence number {i} is here." for i in range(20)])
    split_a = deterministic_split_text(text, seed=42)
    split_b = deterministic_split_text(text, seed=42)
    assert split_a == split_b

    # Ensure no line overlap between train, val, and test
    train_lines = set(split_a.train_text.splitlines())
    val_lines = set(split_a.val_text.splitlines())
    test_lines = set(split_a.test_text.splitlines())
    assert train_lines.isdisjoint(val_lines)
    assert train_lines.isdisjoint(test_lines)
    assert val_lines.isdisjoint(test_lines)

    ds = SlidingWindowDataset([10, 11, 12, 13, 14, 15], seq_len=4, stride=1)
    assert len(ds) == 2
    inp0, tgt0 = ds[0]
    assert inp0.tolist() == [10, 11, 12, 13]
    assert tgt0.tolist() == [11, 12, 13, 14]
