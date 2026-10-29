"""Answer parsers for GSM8K numeric and ARC multiple-choice responses."""

import re


_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)"
)
_SCALAR_NUMBER_PATTERN = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
)
_BOXED_START_PATTERN = re.compile(r"\\boxed\s*\{")
_TEXT_WRAPPER_PATTERN = re.compile(r"\\text\s*\{([^{}]*)\}")
_ARC_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z]|\d)\)?(?![A-Za-z0-9_])")


def _last_boxed_content(text: str) -> str | None:
    last_content = None
    position = 0
    while match := _BOXED_START_PATTERN.search(text, position):
        opening_brace = match.end() - 1
        depth = 0
        for index in range(opening_brace, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    last_content = text[opening_brace + 1 : index]
                    position = index + 1
                    break
        else:
            position = match.end()
    return last_content


def _parse_boxed_number(content: str) -> float | None:
    content = content.replace("$", "")
    while True:
        unwrapped = _TEXT_WRAPPER_PATTERN.sub(r"\1", content)
        if unwrapped == content:
            break
        content = unwrapped

    content = "".join(content.split())
    if not _SCALAR_NUMBER_PATTERN.fullmatch(content):
        return None
    return float(content.replace(",", ""))


def parse_gsm8k_number(text: str) -> float | None:
    """Return a boxed number, the final #### number, or the final number in text."""
    boxed_content = _last_boxed_content(text)
    if boxed_content is not None:
        boxed_number = _parse_boxed_number(boxed_content)
        if boxed_number is not None:
            return boxed_number

    answer_text = text.rsplit("####", 1)[-1] if "####" in text else text
    matches = list(_NUMBER_PATTERN.finditer(answer_text))
    if not matches:
        return None
    return float(matches[-1].group().replace(",", ""))


def gsm8k_number_format(text: str) -> str:
    """Return which GSM8K parsing rule finds the answer: boxed, hash, or fallback."""
    boxed_content = _last_boxed_content(text)
    if boxed_content is not None and _parse_boxed_number(boxed_content) is not None:
        return "boxed"

    if "####" in text:
        answer_text = text.rsplit("####", 1)[-1]
        if _NUMBER_PATTERN.search(answer_text):
            return "hash"
    return "fallback"


def parse_arc_letter(text: str, num_choices: int) -> str | None:
    """Return the last valid ARC answer token as an uppercase letter."""
    if not 1 <= num_choices <= 26:
        return None

    last_answer = None
    for match in _ARC_TOKEN_PATTERN.finditer(text):
        token = match.group(1)
        if token.isdigit():
            choice_number = int(token)
            if 1 <= choice_number <= num_choices:
                last_answer = chr(ord("A") + choice_number - 1)
        else:
            letter = token.upper()
            if ord("A") <= ord(letter) < ord("A") + num_choices:
                last_answer = letter
    return last_answer
