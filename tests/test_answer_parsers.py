import unittest

from src.answer_parsers import parse_arc_letter, parse_gsm8k_number


class ParseGSM8KNumberTests(unittest.TestCase):
    def test_hash_answer_with_thousands_separator(self):
        self.assertEqual(parse_gsm8k_number("work #### 1,000"), 1000.0)

    def test_negative_number(self):
        self.assertEqual(parse_gsm8k_number("#### -42"), -42.0)

    def test_decimal(self):
        self.assertEqual(parse_gsm8k_number("#### 3.125"), 3.125)

    def test_missing_number(self):
        self.assertIsNone(parse_gsm8k_number("#### no numeric answer"))

    def test_last_number_fallback(self):
        self.assertEqual(parse_gsm8k_number("There are 3 groups of 12."), 12.0)

    def test_uses_text_after_last_hash_marker(self):
        self.assertEqual(parse_gsm8k_number("#### 10 then #### -2.5"), -2.5)

    def test_boxed_number(self):
        self.assertEqual(parse_gsm8k_number(r"\boxed{72}"), 72.0)

    def test_boxed_number_with_thousands_separator(self):
        self.assertEqual(
            parse_gsm8k_number(r"The final answer is: \[ \boxed{1,248} \]"),
            1248.0,
        )

    def test_boxed_number_with_dollar_delimiters(self):
        self.assertEqual(parse_gsm8k_number(r"$\boxed{5}$ dollars to buy"), 5.0)

    def test_boxed_number_precedes_hash_answer(self):
        self.assertEqual(parse_gsm8k_number(r"\boxed{10} #### 12"), 10.0)

    def test_last_boxed_value_wins(self):
        self.assertEqual(parse_gsm8k_number(r"\boxed{3} then \boxed{7}"), 7.0)

    def test_unparseable_boxed_expression_falls_back_to_last_number(self):
        self.assertEqual(
            parse_gsm8k_number(r"\boxed{\frac{84}{2}} and calculation = 42"),
            42.0,
        )


class ParseARCLetterTests(unittest.TestCase):
    def test_parenthesized_letter(self):
        self.assertEqual(parse_arc_letter("(B)", 4), "B")

    def test_answer_label_and_lowercase_letter(self):
        self.assertEqual(parse_arc_letter("Answer: c", 4), "C")

    def test_numeric_choice_maps_to_letter(self):
        self.assertEqual(parse_arc_letter("2", 4), "B")

    def test_out_of_range_letter(self):
        self.assertIsNone(parse_arc_letter("E", 4))

    def test_last_valid_match_wins(self):
        self.assertEqual(parse_arc_letter("First A, final answer: (d)", 4), "D")

    def test_none_when_no_valid_answer(self):
        self.assertIsNone(parse_arc_letter("Answer: E", 4))


if __name__ == "__main__":
    unittest.main()
