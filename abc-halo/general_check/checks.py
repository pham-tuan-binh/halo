"""Deterministic scorers of the general check: IFEval-style instruction checkers (our implementation of the
instruction types we use, following IFEval's definitions), multiple-choice letter, final number, and one function call."""

from __future__ import annotations

import json
import re

# --- instruction following -------------------------------------------------------------------------------------

_REL = {"at least": lambda n, k: n >= k, "less than": lambda n, k: n < k}


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text)


def _sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


def _paragraphs(text: str) -> list[str]:
    return [p for p in re.split(r"\s?\*\*\*\s?", text) if p.strip()]


def _no_comma(r, k):
    return "," not in r


def _number_words(r, k):
    return _REL[k["relation"]](len(_words(r)), k["num_words"])


def _number_sentences(r, k):
    return _REL[k["relation"]](_sentences(r), k["num_sentences"])


def _forbidden(r, k):
    return not any(re.search(rf"\b{re.escape(w)}\b", r, re.I) for w in k["forbidden_words"])


def _highlights(r, k):
    marks = [m for m in re.findall(r"\*[^\n\*]*\*", r) if m.strip("*").strip()]
    marks += [m for m in re.findall(r"\*\*[^\n\*]*\*\*", r) if m.strip("*").strip()]
    return len(marks) >= k["num_highlights"]


def _frequency(r, k):
    n = len(re.findall(rf"\b{re.escape(k['keyword'])}\b", r, re.I))
    return _REL[k["relation"]](n, k["frequency"])


def _quotation(r, k):
    s = r.strip()
    return len(s) > 1 and s[0] == '"' and s[-1] == '"'


def _lowercase(r, k):
    return r == r.lower() and r != r.upper()


def _uppercase(r, k):
    return r == r.upper() and r != r.lower()


def _existence(r, k):
    return all(re.search(rf"\b{re.escape(w)}\b", r, re.I) for w in k["keywords"])


def _title(r, k):
    return any(t.strip() for t in re.findall(r"<<([^\n]+)>>", r))


def _letter_frequency(r, k):
    n = r.lower().count(k["letter"].lower())
    return _REL[k["let_relation"]](n, k["let_frequency"])


def _bullets(r, k):
    n = len(re.findall(r"^\s*\*[^\*].*$", r, re.M)) + len(re.findall(r"^\s*-.*$", r, re.M))
    return n == k["num_bullets"]


def _placeholders(r, k):
    return len(re.findall(r"\[.*?\]", r)) >= k["num_placeholders"]


def _paragraph_count(r, k):
    return len(_paragraphs(r)) == k["num_paragraphs"]


def _end(r, k):
    return r.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower())


def _postscript(r, k):
    marker = k["postscript_marker"].strip()
    pattern = r"\s*p\.\s?p\.\s?s.*$" if marker.lower() == "p.p.s" else r"\s*p\.\s?s\..*$" if marker.lower() == "p.s." \
        else rf"\s*{re.escape(marker.lower())}.*$"
    return bool(re.search(pattern, r.lower(), re.M))


def _capital_words(r, k):
    n = len([w for w in _words(r) if w.isupper()])
    return _REL[k["capital_relation"]](n, k["capital_frequency"])


def _json(r, k):
    s = r.strip()
    s = re.sub(r"^```(?:json|Json|JSON)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def _sections(r, k):
    parts = re.split(rf"\s?{re.escape(k['section_spliter'])}\s?\d+\s?", r)
    return len(parts) - 1 >= k["num_sections"]


def _constrained(r, k):
    return any(c in r for c in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


def _repeat(r, k):
    return r.strip().lower().startswith(k["prompt_to_repeat"].strip().lower())


IFEVAL_CHECKERS = {
    "punctuation:no_comma": _no_comma,
    "length_constraints:number_words": _number_words,
    "length_constraints:number_sentences": _number_sentences,
    "length_constraints:number_paragraphs": _paragraph_count,
    "keywords:forbidden_words": _forbidden,
    "keywords:frequency": _frequency,
    "keywords:existence": _existence,
    "keywords:letter_frequency": _letter_frequency,
    "detectable_format:number_highlighted_sections": _highlights,
    "detectable_format:title": _title,
    "detectable_format:number_bullet_lists": _bullets,
    "detectable_format:json_format": _json,
    "detectable_format:multiple_sections": _sections,
    "detectable_format:constrained_response": _constrained,
    "detectable_content:number_placeholders": _placeholders,
    "detectable_content:postscript": _postscript,
    "startend:quotation": _quotation,
    "startend:end_checker": _end,
    "change_case:english_lowercase": _lowercase,
    "change_case:english_capital": _uppercase,
    "change_case:capital_word_frequency": _capital_words,
    "combination:repeat_prompt": _repeat,
}


def score_instruction(reply: str, check: dict) -> bool:
    """Strict prompt-level: every instruction of the prompt holds."""
    return all(IFEVAL_CHECKERS[i](reply, {kk: v for kk, v in k.items() if v is not None})
               for i, k in zip(check["instruction_id_list"], check["kwargs"]))


# --- knowledge, math, tool use ------------------------------------------------------------------------------------


def score_knowledge(reply: str, check: dict) -> bool:
    m = re.search(r"\b([ABCD])\b", reply.strip().split("\n")[-1]) or re.search(r"\b([ABCD])\b", reply)
    return bool(m) and m.group(1) == check["answer"]


def _number(s: str) -> float | None:
    try:
        return float(s.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def score_math(reply: str, check: dict) -> bool:
    m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", reply)
    got = _number(m[-1]) if m else None
    if got is None:
        nums = re.findall(r"-?[\d,]*\.?\d+", reply)
        got = _number(nums[-1]) if nums else None
    want = _number(check["answer"])
    return got is not None and want is not None and abs(got - want) < 1e-6


def _value_ok(got, allowed: list) -> bool:
    for a in allowed:
        if a == "" and got is None:
            return True
        if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(got, (int, float)):
            if abs(float(got) - float(a)) < 1e-9:
                return True
        elif isinstance(a, str) and isinstance(got, str):
            if a.strip().lower() == got.strip().lower():
                return True
        elif a == got:
            return True
    return False


def parse_call(reply: str) -> dict | None:
    s = reply.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        call = json.loads(s[start:end + 1])
    except ValueError:
        return None
    return call if isinstance(call, dict) and "name" in call else None


def score_tool(reply: str, check: dict) -> bool:
    """BFCL-simple style: the function name, every required argument with an allowed value, no unknown argument."""
    call = parse_call(reply)
    if call is None:
        return False
    args = call.get("arguments") or {}
    if not isinstance(args, dict):
        return False
    for truth in check["ground_truth"]:
        (name, allowed), = truth.items()
        if call["name"] != name:
            continue
        if set(args) - set(allowed):
            continue
        if all(_value_ok(args.get(arg), vals) if arg in args else "" in vals for arg, vals in allowed.items()):
            return True
    return False


SCORERS = {"instruction": score_instruction, "knowledge": score_knowledge, "math": score_math, "tool": score_tool}
