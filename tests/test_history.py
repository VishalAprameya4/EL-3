"""Tests for context-aware answering: history trimming and request validation (no models, no Ollama).

Run:  python tests/test_history.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import ollama_client  # noqa: E402
from app.web_server import valid_history  # noqa: E402


def turn(role, content):
    return {"role": role, "content": content}


def test_no_history_is_system_plus_message():
    msgs = ollama_client.build_messages("SYS", "hi", None)
    assert msgs == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]


def test_history_kept_in_order_before_message():
    history = [turn("user", "one"), turn("assistant", "two")]
    msgs = ollama_client.build_messages("SYS", "three", history)
    assert [m["content"] for m in msgs] == ["SYS", "one", "two", "three"]
    assert msgs[-1]["role"] == "user"


def test_oldest_turns_dropped_first_and_newest_kept():
    old = [turn("user", "a" * 2000), turn("assistant", "b" * 2000)]
    new = [turn("user", "c" * 500), turn("assistant", "d" * 500)]
    msgs = ollama_client.build_messages("SYS", "x", old + new)
    contents = [m["content"] for m in msgs]
    assert contents[-1] == "x"
    assert "c" * 500 in contents and "d" * 500 in contents
    assert "a" * 2000 not in contents and "b" * 2000 not in contents


def test_history_stays_within_budget():
    history = []
    for i in range(20):
        history += [turn("user", f"q{i} " + "x" * 400), turn("assistant", f"a{i} " + "y" * 400)]
    msgs = ollama_client.build_messages("SYS", "now", history)
    kept = sum(len(m["content"]) for m in msgs if m["role"] != "system") - len("now")
    assert kept <= ollama_client.HISTORY_CHAR_BUDGET


def test_valid_history_accepts_well_formed_list():
    assert valid_history([])
    assert valid_history([turn("user", "hi"), turn("assistant", "hello")])


def test_valid_history_rejects_bad_shapes():
    assert not valid_history("not a list")
    assert not valid_history([{"role": "system", "content": "x"}])
    assert not valid_history([{"role": "user", "content": 5}])
    assert not valid_history([{"role": "user"}])
    assert not valid_history(["user: hi"])
    assert not valid_history([turn("user", "x")] * 17)
    assert not valid_history([turn("user", "x" * 12_001)])


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)}/{len(tests)} passed")
