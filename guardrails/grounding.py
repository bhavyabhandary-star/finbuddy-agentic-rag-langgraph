"""Runtime grounding check: is the generated answer supported by the retrieved text?

Until now faithfulness was only measured OFFLINE (RAGAS on a handful of questions). This
is the cheap, classical (non-LLM, per constraint 1) check that runs on every English
policy answer: a model that "helpfully" adds a worked example with a number the
regulation never states -- a real failure mode for lending answers -- is caught here
instead of being served as if it were policy.

It is deliberately lexical, so it is conservative in one direction: it can reject a
correct answer that paraphrases heavily (a false escalation, which costs a human
hand-off), but it will not pass an invented figure. Not applied to Hindi/Kannada, where
a translated answer shares no words with the English source.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from config.settings import GROUNDING_MIN_WORD_OVERLAP

_NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD_PATTERN = re.compile(r"[a-z]{4,}")
_STOPWORDS = frozenset(
    """that this with from have been will your their there which would about under into than then
    them they when where what shall must also such these those only more most some other over
    each very just like make made does done while upon within without whether being because
    please sorry help human coach connect""".split()
)
# Spelled-out numbers count as the digit form. Compounds are read whole: "forty-eight" is 48 (not 8), and
# "two hundred and fifty" is 250.
_ONES = dict(zip("one two three four five six seven eight nine".split(), range(1, 10)))
_TEENS = dict(zip("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(10, 20)))
_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
_NUMBER_VALUES = {**_ONES, **_TEENS, **_TENS}
_SEPARATOR = r"(?:\s*[-\u2010\u2011]\s*|\s+)"
_BELOW_100 = rf"(?:(?:{'|'.join(_TENS)})(?:{_SEPARATOR}(?:{'|'.join(_ONES)}))?|{'|'.join(_TEENS)}|{'|'.join(_ONES)})"
_NUMBER_PHRASE = re.compile(
    rf"\b(?:(?:{_BELOW_100}{_SEPARATOR})?hundred(?:{_SEPARATOR}(?:and{_SEPARATOR})?{_BELOW_100})?|{_BELOW_100})\b"
)

# A bare digit check passes "5 lakhs" whenever the source says "5%": the 5 is in the text, the unit is wrong. A figure that
# carries a magnitude or percentage unit must therefore appear with that same unit in the retrieved text.
_QUANTITY_PATTERN = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(%|per\s*cent|percent|lakhs?|crores?|millions?|billions?|thousands?)")


@dataclass
class GroundingResult:
    grounded: bool
    word_overlap: float
    ungrounded_numbers: list[str] = field(default_factory=list)
    reason: str = ""


def _phrase_value(match: re.Match) -> str:
    words = [w for w in re.split(r"[\s\u2010\u2011-]+", match.group(0)) if w != "and"]
    if "hundred" not in words:
        return str(sum(_NUMBER_VALUES[w] for w in words))
    at = words.index("hundred")
    hundreds = sum(_NUMBER_VALUES[w] for w in words[:at]) or 1
    return str(hundreds * 100 + sum(_NUMBER_VALUES[w] for w in words[at + 1:]))


def _digits(text: str) -> str:
    """Lower-case text with spelled-out numbers turned into digits."""
    return _NUMBER_PHRASE.sub(_phrase_value, text.lower())


def _numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", "").rstrip(".") for m in _NUMBER_PATTERN.finditer(_digits(text))}


def _unit(raw: str) -> str:
    raw = re.sub(r"\s+", "", raw)
    if raw == "%" or raw.startswith("per"):  # "%", "percent", "per cent"
        return "percent"
    return raw.rstrip("s")  # lakhs -> lakh, crores -> crore


def _quantities(text: str) -> set[tuple[str, str]]:
    """(number, unit) pairs, e.g. {("5", "percent"), ("2", "crore")}, so "five per cent" in a source matches "5%" in an
    answer."""
    return {(num.replace(",", "").rstrip("."), _unit(unit)) for num, unit in _QUANTITY_PATTERN.findall(_digits(text))}


def _stem(word: str) -> str:
    return word[:5]  # crude on purpose: "consent"/"consents", "stored"/"storage" must match


def _content_words(text: str) -> set[str]:
    return {_stem(w) for w in _WORD_PATTERN.findall(text.lower()) if w not in _STOPWORDS}


def check_grounding(answer: str, context_chunks: list[str], query: str = "") -> GroundingResult:
    context = "\n".join(context_chunks)
    allowed_numbers = _numbers(context) | _numbers(query)
    ungrounded = sorted(n for n in _numbers(answer) if n not in allowed_numbers)
    if ungrounded:
        return GroundingResult(
            False, 0.0, ungrounded, f"answer states figure(s) not in the retrieved text: {', '.join(ungrounded)}"
        )

    allowed_quantities = _quantities(context) | _quantities(query)
    wrong_unit = sorted(f"{n} {u}" for n, u in _quantities(answer) if (n, u) not in allowed_quantities)
    if wrong_unit:
        return GroundingResult(
            False, 0.0, wrong_unit, f"answer states figure(s) with a unit the retrieved text does not give: {', '.join(wrong_unit)}"
        )

    answer_words = _content_words(answer)
    if not answer_words:
        return GroundingResult(True, 1.0)
    overlap = len(answer_words & _content_words(context + " " + query)) / len(answer_words)
    if overlap < GROUNDING_MIN_WORD_OVERLAP:
        return GroundingResult(
            False, overlap, [], f"only {overlap:.0%} of the answer's content words appear in the retrieved text"
        )
    return GroundingResult(True, overlap)
