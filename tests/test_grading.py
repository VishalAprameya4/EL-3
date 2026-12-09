"""Tests for scripts/grade_answers.py – the tricky cases we've actually seen.

Run:  python tests/test_grading.py      (or pytest, if installed)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from grade_answers import extract, grade, norm_math  # noqa: E402

MCQ = "Which is a noble gas?\nA. Oxygen\nB. Neon\nC. Nitrogen\nD. Iron\nE. Carbon\nF. Gold\nG. Tin\nH. Lead\nI. Zinc\nJ. Copper"


def item(gold, message="q"):
    return {"gold": gold, "message": message}


def text(*aliases):
    return item({"type": "text", "aliases": list(aliases)})


def choice(letter):
    return item({"type": "choice", "answer": letter}, MCQ)


def ok(reply, it):
    return grade(reply, it)[0] == 1


# ---- where the answer is found ----
def test_final_answer_line_wins():
    assert extract("blah \\boxed{3}\nFinal answer: 4") == ("4", "final_answer")


def test_last_final_answer_line_is_used():
    assert extract("Final answer: 3\nwait, no.\nFinal answer: 4")[0] == "4"


def test_bold_final_answer():
    assert extract("**Final answer:** Paris")[0] == "Paris"


def test_final_answer_on_next_line():
    assert extract("Final answer:\nParis")[0] == "Paris"


def test_boxed_when_no_final_line():
    assert extract("so the result is \\boxed{\\frac{1}{2}}.") == ("\\frac{1}{2}", "boxed")


def test_last_line_fallback():
    assert extract("Foals") == ("Foals", "last_line")


# ---- text ----
def test_text_alias_contained():
    assert ok("Final answer: Xenon", text("XENON", "Xenon100"))


def test_text_wrong():
    assert not ok("Final answer: Krypton", text("XENON"))


def test_text_case_and_article():
    assert ok("Final answer: The Beatles", text("Beatles"))


def test_text_no_partial_word_match():
    assert not ok("Final answer: Colter", text("Colt"))


def test_text_year_only_is_wrong_against_full_date():
    # known grading noise, kept strict on purpose (Notes/02): "2007" vs "June 29, 2007"
    assert not ok("Final answer: 2007", text("June 29, 2007"))


def test_text_short_number_vs_wordy_gold():
    # known: NQ gold "about 53 years old", model says "53" -> strict rule says wrong
    assert not ok("Final answer: 53", text("about 53 years old"))


# ---- numbers ----
NUM = item({"type": "number", "answer": "18"})


def test_number_plain():
    assert ok("Final answer: 18", NUM)


def test_number_with_dollar_and_words():
    assert ok("Final answer: $18 per day", NUM)


def test_number_decimal_equal():
    assert ok("Final answer: 18.00", NUM)


def test_number_thousands():
    assert ok("Final answer: 1,800", item({"type": "number", "answer": "1800"}))


def test_number_wrong():
    assert not ok("Final answer: 19", NUM)


def test_number_boxed():
    assert ok("... \\boxed{18}", NUM)


# ---- maths ----
def m(ans):
    return item({"type": "math", "answer": ans})


def test_math_frac_forms():
    assert ok("Final answer: $\\dfrac{1}{2}$", m("\\frac12"))
    assert ok("Final answer: 1/2", m("\\frac{1}{2}"))
    assert ok("Final answer: 0.5", m("\\frac{1}{2}"))


def test_math_sqrt():
    assert ok("Final answer: \\sqrt{10}", m("\\sqrt{10}"))
    assert ok("Final answer: $\\sqrt2$", m("\\sqrt{2}"))   # LaTeX: \\sqrt10 would be sqrt(1)0


def test_math_tuple_and_spaces():
    assert ok("Final answer: (2, 3)", m("(2,3)"))


def test_math_x_equals():
    assert ok("Final answer: x = 5", m("5"))


def test_math_text_letter():
    assert norm_math("\\text{(C)}") == "(C)"


def test_math_minus_inside_frac():
    assert ok("Final answer: k = -\\frac{33}{2}", m("k = \\frac{-33}{2}"))


def test_math_wrong():
    assert not ok("Final answer: \\sqrt{11}", m("\\sqrt{10}"))


def test_math_degrees():
    assert ok("Final answer: 30^\\circ", m("30"))


def test_math_inline_latex_with_trailing_period():
    assert ok("Final answer: \\(2 + \\sqrt{3}\\).", m("2 + \\sqrt{3}"))
    assert ok("Final answer: \\(\\frac{24}{35}\\).", m("\\frac{24}{35}"))
    assert ok("Final answer: \\[\\frac{1}{2}\\].", m("\\frac{1}{2}"))


# ---- multiple choice ----
def test_mcq_letter():
    assert ok("Final answer: B", choice("B"))


def test_mcq_letter_with_text():
    assert ok("Final answer: B. Neon", choice("B"))


def test_mcq_bracketed():
    assert ok("Final answer: (B)", choice("B"))


def test_mcq_two_letters_is_wrong():
    assert not ok("Final answer: B and F", choice("B"))


def test_mcq_comma_letters_is_wrong():
    assert not ok("Final answer: B, F", choice("B"))


def test_mcq_no_letter_exact_option_text():
    assert ok("Final answer: Neon", choice("B"))


def test_mcq_no_letter_value_only_is_wrong():
    # v1 trial: "3.89 eV" with no letter and not exactly an option -> wrong
    assert not ok("Final answer: 3.89 eV", choice("B"))


def test_mcq_answer_is_phrase():
    assert ok("The answer is (B).", choice("B"))


def test_mcq_letter_then_correction_text():
    # v1 trial: "Final answer: B is also correct" -> starts with exactly one letter
    assert ok("Final answer: B is also correct", choice("B"))


def test_mcq_word_I_is_not_option_I():
    assert ok("I think the answer is B", choice("B"))


def test_mcq_A_is_correct():
    assert ok("Final answer: A is correct", choice("A"))


def test_mcq_word_A_is_not_option_A():
    assert ok("A noble gas is option B", choice("B"))


def test_mcq_wrong_letter():
    assert not ok("Final answer: C", choice("B"))


def test_empty_reply_is_wrong():
    assert not ok("", choice("B"))


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except AssertionError:
            failed += 1
            print(f"FAIL  {name}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
