"""Tests for deterministic head+tail token truncation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from router_utils import truncate_message  # noqa: E402


class DummyTokenizer:
    """Whitespace-based tokenizer for fast deterministic unit tests."""

    mask_token = "[MASK]"

    def __call__(self, text, add_special_tokens=False):
        if not text:
            return {"input_ids": []}
        return {"input_ids": text.split()}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(ids)


def test_short_message_untouched():
    tok = DummyTokenizer()
    msg = "What is 2 + 2?"
    out, trunc, orig_len, final_len = truncate_message(msg, tok, max_tokens=10)
    assert out == msg
    assert trunc is False
    assert orig_len == 5
    assert final_len == 5


def test_exact_boundary_untouched():
    tok = DummyTokenizer()
    msg = " ".join(f"w{i}" for i in range(10))
    out, trunc, orig_len, final_len = truncate_message(msg, tok, max_tokens=10)
    assert out == msg
    assert trunc is False
    assert orig_len == 10
    assert final_len == 10


def test_long_message_keeps_start_and_end():
    tok = DummyTokenizer()
    msg = " ".join(f"w{i}" for i in range(100))
    out, trunc, orig_len, final_len = truncate_message(msg, tok, max_tokens=20)
    assert trunc is True
    assert orig_len == 100
    assert final_len <= 20
    assert out.startswith("w0 w1 w2")
    assert out.endswith("w98 w99")
    assert "w50" not in out


def test_one_over_boundary_truncates():
    tok = DummyTokenizer()
    msg = " ".join(f"w{i}" for i in range(11))
    out, trunc, orig_len, final_len = truncate_message(msg, tok, max_tokens=10)
    assert trunc is True
    assert orig_len == 11
    assert final_len <= 10
    assert out.startswith("w0")
    assert out.endswith("w10")


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
    print(f"{len(tests)}/{len(tests)} passed")
