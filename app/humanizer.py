"""Deterministic, rule-based AI-to-Human text transformation engine."""

from __future__ import annotations

import hashlib
import io
import math
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

from docx import Document

# Invisible zero-width and tracking Unicode characters often embedded by LLMs / watermarks
ZERO_WIDTH_CHARS = {
    "\u200b", "\u200c", "\u200d", "\u200e", "\u200f",
    "\ufeff", "\u2060", "\u00ad", "\u034f", "\u180e",
    "\u2061", "\u2062", "\u2063", "\u2064",
}
ZERO_WIDTH_RE = re.compile("[" + "".join(re.escape(c) for c in ZERO_WIDTH_CHARS) + "]")

# Protected spans: fenced code, inline code, LaTeX display/inline math, URLs, citations
PROTECTED_SPAN_RE = re.compile(
    r"(```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$|https?://\S+|\\cite\{[^}]+\}|\[[0-9,\s-]+\])"
)

# Common AI-generated clichés, transitions, and stiff multi-word phrases
PHRASE_REPLACEMENTS: List[Tuple[str, List[str]]] = [
    (r"\bin today's fast-paced world\b", ["today", "these days", "in modern life"]),
    (r"\bin today's digital age\b", ["today", "in the digital era", "nowadays"]),
    (r"\bit is important to note that\b", ["notably,", "keep in mind that", "worth noting:"]),
    (r"\bit is worth noting that\b", ["notably,", "interestingly,", "one detail to note is that"]),
    (r"\bit goes without saying that\b", ["clearly,", "of course,"]),
    (r"\bdelve into\b", ["explore", "dig into", "examine", "look closely at"]),
    (r"\bdelves into\b", ["explores", "digs into", "examines", "looks closely at"]),
    (r"\bdelving into\b", ["exploring", "digging into", "examining"]),
    (r"\bnavigating the complexities of\b", ["handling", "dealing with", "working through"]),
    (r"\ba testament to\b", ["proof of", "a sign of", "evidence of"]),
    (r"\ba tapestry of\b", ["a mix of", "a blend of", "a range of"]),
    (r"\brich tapestry\b", ["diverse mix", "wide blend"]),
    (r"\bpivotal role\b", ["key role", "central part", "major role"]),
    (r"\bplays a crucial role\b", ["matters a lot", "is central", "is essential"]),
    (r"\bplay a crucial role\b", ["matter a lot", "are central", "are essential"]),
    (r"\bunderscores the importance of\b", ["highlights why", "shows how important it is to focus on"]),
    (r"\bunderscore the importance of\b", ["highlight why", "show how important"]),
    (r"\bfoster a sense of\b", ["build", "encourage", "create"]),
    (r"\bfostering\b", ["building", "encouraging", "supporting"]),
    (r"\bleveraging\b", ["using", "applying", "drawing on"]),
    (r"\bleverage\b", ["use", "apply", "tap into"]),
    (r"\bmultifaceted\b", ["complex", "varied", "layered"]),
    (r"\bholistic approach\b", ["broad approach", "complete view", "well-rounded method"]),
    (r"\bseamless\b", ["smooth", "effortless", "clean"]),
    (r"\bseamlessly\b", ["smoothly", "cleanly", "easily"]),
    (r"\bin conclusion,\b", ["To wrap up,", "Ultimately,", "In short,"]),
    (r"\bto summarize,\b", ["In short,", "Briefly,", "Overall,"]),
    (r"\bfurthermore,\b", ["Also,", "Beyond that,", "On top of that,"]),
    (r"\bmoreover,\b", ["Besides,", "What's more,", "In addition,"]),
    (r"\badditionally,\b", ["Also,", "Plus,", "Along with that,"]),
    (r"\bconsequently,\b", ["As a result,", "So,", "Because of that,"]),
    (r"\bnevertheless,\b", ["Still,", "Even so,", "Yet,"]),
    (r"\bnonetheless,\b", ["Still,", "Even so,", "All the same,"]),
    (r"\bhowever,\b", ["That said,", "Still,", "Even so,", "Yet,"]),
    (r"\btherefore,\b", ["So,", "For that reason,", "As a result,"]),
    (r"\bin addition,\b", ["Also,", "On top of that,", "Plus,"]),
    (r"\bfor example,\b", ["For instance,", "Say,", "As an example,"]),
    (r"\bon the other hand,\b", ["Then again,", "Conversely,", "By contrast,"]),
    (r"\bat the end of the day,\b", ["Ultimately,", "In practice,"]),
    (r"\bin light of this,\b", ["Given this,", "Because of this,"]),
    (r"\bparadigm shift\b", ["major change", "big shift", "turning point"]),
    (r"\bgame-changer\b", ["major breakthrough", "turning point"]),
    (r"\bgroundbreaking\b", ["original", "pioneering", "new"]),
    (r"\bunlock the potential of\b", ["get more out of", "make full use of"]),
    # Common article & technical prose phrases
    (r"\bis changing the way\b", ["is reshaping how", "is transforming how", "is shifting how"]),
    (r"\bare changing the way\b", ["are reshaping how", "are transforming how"]),
    (r"\bcome into the picture\b", ["step in", "make a difference", "fit in"]),
    (r"\bcomes into the picture\b", ["steps in", "makes a difference", "fits in"]),
    (r"\bthis is where\b", ["that's where", "here is where"]),
    (r"\bwhat happens if\b", ["what if"]),
    (r"\binstead of relying only on\b", ["rather than depending solely on", "instead of sticking only to"]),
    (r"\brelying on\b", ["depending on", "counting on", "leaning on"]),
    (r"\bin order to\b", ["to", "so as to"]),
    (r"\bsuch as\b", ["like", "including"]),
    (r"\bas well as\b", ["along with", "and"]),
    (r"\bdue to the fact that\b", ["because", "since"]),
    (r"\ba wide range of\b", ["many kinds of", "a broad set of", "various"]),
    (r"\ba variety of\b", ["several", "different", "multiple"]),
    (r"\bfor the purpose of\b", ["for", "to"]),
    (r"\bin the event that\b", ["if", "whenever"]),
    (r"\bwith respect to\b", ["regarding", "about", "for"]),
    (r"\bin terms of\b", ["regarding", "when it comes to", "for"]),
    (r"\bprior to\b", ["before"]),
    (r"\bsubsequent to\b", ["after"]),
]

# Shared base vocabulary across registers (high-frequency article words)
BASE_SYNONYMS: Dict[str, List[str]] = {
    # Verbs
    "utilize": ["use", "employ", "apply"],
    "utilizes": ["uses", "employs", "applies"],
    "utilized": ["used", "employed", "applied"],
    "utilizing": ["using", "employing", "applying"],
    "demonstrate": ["show", "indicate", "illustrate"],
    "demonstrates": ["shows", "indicates", "illustrates"],
    "demonstrated": ["showed", "indicated", "illustrated"],
    "facilitate": ["enable", "support", "help"],
    "facilitates": ["enables", "supports", "helps"],
    "perform": ["carry out", "run", "handle", "execute"],
    "performs": ["carries out", "runs", "handles", "executes"],
    "performed": ["carried out", "ran", "handled", "executed"],
    "provide": ["offer", "supply", "give", "deliver"],
    "provides": ["offers", "supplies", "gives", "delivers"],
    "provided": ["offered", "supplied", "gave", "delivered"],
    "require": ["need", "demand", "call for"],
    "requires": ["needs", "demands", "calls for"],
    "required": ["needed", "demanded", "took"],
    "establish": ["create", "set up", "form", "build"],
    "establishes": ["creates", "sets up", "forms", "builds"],
    "established": ["created", "set up", "formed", "built"],
    "maintain": ["keep", "support", "manage"],
    "maintains": ["keeps", "supports", "manages"],
    "introduce": ["bring in", "create", "present"],
    "introduces": ["brings in", "creates", "raises"],
    "introduced": ["brought in", "created", "raised"],
    "execute": ["run", "carry out", "launch"],
    "executes": ["runs", "carries out", "launches"],
    "executed": ["ran", "carried out", "launched"],
    "modify": ["change", "alter", "adjust", "edit"],
    "modifies": ["changes", "alters", "adjusts", "edits"],
    "modified": ["changed", "altered", "adjusted", "edited"],
    "access": ["reach", "enter", "read"],
    "accesses": ["reaches", "reads", "opens"],
    "mitigate": ["reduce", "lessen", "ease", "limit"],
    "mitigates": ["reduces", "lessens", "eases", "limits"],
    "augment": ["increase", "expand", "boost"],
    "implement": ["apply", "adopt", "put in place"],
    "implemented": ["applied", "adopted", "put in place"],
    "obtain": ["get", "gain", "acquire"],
    "acquire": ["gain", "get", "pick up"],
    "commence": ["begin", "start"],
    "commenced": ["began", "started"],
    "ascertain": ["determine", "verify", "find"],
    "elucidate": ["clarify", "explain"],
    "ensure": ["make sure", "guarantee", "verify"],
    "ensures": ["makes sure", "guarantees", "verifies"],
    "allow": ["let", "enable", "permit"],
    "allows": ["lets", "enables", "permits"],
    "enable": ["allow", "help", "let"],
    "enables": ["allows", "helps", "lets"],
    "reduce": ["cut", "lower", "trim"],
    "reduces": ["cuts", "lowers", "trims"],
    "improve": ["boost", "refine", "upgrade"],
    "improves": ["boosts", "refines", "upgrades"],
    "contain": ["hold", "include", "house"],
    "contains": ["holds", "includes", "houses"],
    # Adjectives & Adverbs
    "significant": ["major", "notable", "substantial", "real"],
    "significantly": ["notably", "sharply", "greatly", "clearly"],
    "important": ["key", "major", "critical", "serious"],
    "unexpected": ["unplanned", "surprise", "unintended", "sudden"],
    "sensitive": ["private", "confidential", "protected"],
    "isolated": ["separate", "sandboxed", "contained"],
    "traditional": ["conventional", "standard", "classic"],
    "unrestricted": ["open", "unlimited", "full", "unchecked"],
    "previously": ["before", "earlier", "formerly"],
    "subsequently": ["later", "afterward", "then"],
    "approximately": ["roughly", "about", "around", "nearly"],
    "numerous": ["many", "several", "countless", "various"],
    "paramount": ["essential", "vital", "primary"],
    "comprehensive": ["thorough", "complete", "full"],
    "predominantly": ["mainly", "largely", "mostly"],
    "adequate": ["sufficient", "enough", "solid"],
    "malicious": ["harmful", "hostile", "rogue"],
    "lightweight": ["compact", "minimal", "slim"],
    "stronger": ["tighter", "firmer", "tougher"],
    "effective": ["reliable", "solid", "useful"],
    "effectively": ["well", "reliably", "cleanly"],
    "efficient": ["fast", "streamlined", "lean"],
    "efficiently": ["smoothly", "quickly", "cleanly"],
    "essential": ["vital", "crucial", "core"],
    "complex": ["intricate", "involved", "layered"],
    "potential": ["possible", "likely", "emerging"],
    "typically": ["usually", "often", "normally"],
    "currently": ["now", "at present", "right now"],
    "specifically": ["in particular", "especially", "precisely"],
    "directly": ["straight", "immediately", "firsthand"],
    # Nouns & Connectors
    "applications": ["apps", "software", "programs"],
    "application": ["app", "program", "tool"],
    "developers": ["engineers", "programmers", "builders"],
    "developer": ["engineer", "programmer", "builder"],
    "environments": ["setups", "workspaces", "sandboxes"],
    "environment": ["setup", "workspace", "system"],
    "tasks": ["jobs", "work", "operations"],
    "task": ["job", "piece of work", "operation"],
    "effort": ["work", "labor", "time"],
    "concern": ["risk", "issue", "worry"],
    "concerns": ["risks", "issues", "worries"],
    "information": ["data", "details", "records"],
    "instructions": ["commands", "directives", "prompts"],
    "boundary": ["barrier", "wall", "line"],
    "methodology": ["method", "approach", "technique"],
    "endeavor": ["attempt", "effort", "try"],
    "individuals": ["people", "users", "folks"],
    "thereby": ["thus", "so"],
    "wherein": ["where"],
}

# Register-specific overrides on top of BASE_SYNONYMS
REGISTER_OVERRIDES: Dict[str, Dict[str, List[str]]] = {
    "academic": {
        "applications": ["software systems", "applications"],
        "developers": ["practitioners", "engineers", "developers"],
        "important": ["critical", "essential", "notable"],
        "concern": ["risk", "vulnerability", "issue"],
        "effort": ["manual effort", "labor"],
    },
    "editorial": {
        "individuals": ["people", "readers", "folks"],
        "applications": ["apps", "tools", "software"],
        "modify": ["tweak", "change", "edit"],
        "modifies": ["tweaks", "changes", "edits"],
    },
    "business": {
        "applications": ["systems", "platforms", "tools"],
        "developers": ["engineering teams", "engineers"],
        "concern": ["exposure", "risk", "gap"],
        "mitigate": ["reduce", "lower", "limit"],
    },
    "casual": {
        "applications": ["apps", "programs"],
        "developers": ["devs", "coders", "engineers"],
        "subsequently": ["then", "later"],
        "numerous": ["lots of", "many"],
        "purchase": ["buy"],
        "purchased": ["bought"],
    },
}

CONTRACTIONS: List[Tuple[str, str]] = [
    (r"\bdo not\b", "don't"),
    (r"\bdoes not\b", "doesn't"),
    (r"\bdid not\b", "didn't"),
    (r"\bcannot\b", "can't"),
    (r"\bcan not\b", "can't"),
    (r"\bwill not\b", "won't"),
    (r"\bwould not\b", "wouldn't"),
    (r"\bcould not\b", "couldn't"),
    (r"\bshould not\b", "shouldn't"),
    (r"\bis not\b", "isn't"),
    (r"\bare not\b", "aren't"),
    (r"\bwas not\b", "wasn't"),
    (r"\bwere not\b", "weren't"),
    (r"\bit is\b", "it's"),
    (r"\bthat is\b", "that's"),
    (r"\bthere is\b", "there's"),
    (r"\bthey are\b", "they're"),
    (r"\bwe are\b", "we're"),
    (r"\byou are\b", "you're"),
]


@dataclass
class HumanizeResult:
    """Output and telemetry from a humanization pass."""

    text: str
    words_in: int
    words_out: int
    watermarks_removed: int
    cliches_replaced: int
    synonyms_swapped: int
    sentences_restructured: int
    burstiness_before: float
    burstiness_after: float
    elapsed_ms: float


def _build_vocab(register: str) -> Dict[str, List[str]]:
    vocab = dict(BASE_SYNONYMS)
    vocab.update(REGISTER_OVERRIDES.get(register, {}))
    return vocab


def _deterministic_pick(options: List[str], seed_text: str) -> str:
    """Pick an option deterministically based on token context hash."""
    if len(options) == 1:
        return options[0]
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % len(options)
    return options[idx]


def _match_case(source: str, target: str) -> str:
    """Apply the capitalization pattern of `source` onto `target`."""
    if not source:
        return target
    if source.isupper() and len(source) > 1:
        return target.upper()
    if source[0].isupper():
        return target[0].upper() + target[1:]
    return target.lower()


def _sentence_burstiness(text: str) -> float:
    """Compute standard deviation of sentence word counts (higher = more human rhythm)."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sentences) < 2:
        return 0.0
    lengths = [len(s.split()) for s in sentences]
    mean = sum(lengths) / len(lengths)
    variance = sum((x - mean) ** 2 for x in lengths) / len(lengths)
    return round(math.sqrt(variance), 2)


def _strip_watermarks(text: str) -> Tuple[str, int]:
    """Remove invisible zero-width characters and normalize AI typographic markers."""
    removed = len(ZERO_WIDTH_RE.findall(text))
    cleaned = ZERO_WIDTH_RE.sub("", text)
    nb_count = cleaned.count("\u00a0")
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    return cleaned, removed + nb_count


def _replace_phrases(text: str, intensity: int) -> Tuple[str, int]:
    """Replace overused AI phrases and stiff transitions with natural alternatives."""
    if intensity <= 0:
        return text, 0
    count = 0
    out = text
    for pattern, choices in PHRASE_REPLACEMENTS:
        regex = re.compile(pattern, re.IGNORECASE)

        def _repl(match: re.Match) -> str:
            nonlocal count
            h = int.from_bytes(
                hashlib.md5(f"{match.group(0)}:{match.start()}".encode()).digest()[:2],
                "big",
            ) % 100
            if h >= intensity:
                return match.group(0)
            count += 1
            chosen = _deterministic_pick(choices, f"{match.group(0)}:{match.start()}")
            return _match_case(match.group(0), chosen)

        out = regex.sub(_repl, out)
    return out, count


def _swap_synonyms(
    text: str,
    register: str,
    intensity: int,
    word_count_parity: bool,
) -> Tuple[str, int]:
    """Swap stiff vocabulary with register-appropriate synonyms."""
    if intensity <= 0:
        return text, 0
    vocab = _build_vocab(register)
    swaps = 0

    def _word_repl(match: re.Match) -> str:
        nonlocal swaps
        word = match.group(0)
        lower = word.lower()
        if lower not in vocab:
            return word
        candidates = vocab[lower]
        if word_count_parity:
            candidates = [c for c in candidates if len(c.split()) == 1]
            if not candidates:
                return word
        h = int.from_bytes(
            hashlib.md5(f"{lower}:{match.start()}".encode()).digest()[:2],
            "big",
        ) % 100
        if h >= intensity:
            return word
        swaps += 1
        chosen = _deterministic_pick(candidates, f"{lower}:{match.start()}")
        return _match_case(word, chosen)

    out = re.sub(r"\b[A-Za-z]+\b", _word_repl, text)
    return out, swaps


def _vary_rhythm(text: str, register: str, intensity: int) -> Tuple[str, int]:
    """Increase sentence-length burstiness and apply register-appropriate contractions."""
    restructured = 0
    out = text

    # Normalize excessive AI em-dashes (" — " -> ", " or " - ")
    em_dash_re = re.compile(r"\s*—\s*")
    if em_dash_re.search(out):
        def _dash_repl(m: re.Match) -> str:
            nonlocal restructured
            restructured += 1
            return _deterministic_pick([", ", " - "], str(m.start()))
        out = em_dash_re.sub(_dash_repl, out)

    # Split semicolon-joined clauses when intensity >= 40
    if intensity >= 40:
        semi_re = re.compile(r";\s+(?=[a-z])")
        parts = semi_re.split(out)
        if len(parts) > 1:
            rebuilt = [parts[0]]
            for p in parts[1:]:
                restructured += 1
                rebuilt.append(p[0].upper() + p[1:] if p else p)
            out = ". ".join(rebuilt)

    # Apply natural contractions for editorial and casual registers
    if register in {"editorial", "casual"} and intensity >= 30:
        for pat, repl in CONTRACTIONS:
            regex = re.compile(pat, re.IGNORECASE)
            def _c_repl(m: re.Match) -> str:
                nonlocal restructured
                restructured += 1
                return _match_case(m.group(0), repl)
            out = regex.sub(_c_repl, out)

    return out, restructured


def _transform_plain_segment(
    segment: str,
    register: str,
    intensity: int,
    strip_watermarks: bool,
    replace_cliches: bool,
    vary_rhythm: bool,
    word_count_parity: bool,
) -> Tuple[str, int, int, int, int]:
    """Transform a non-code, non-math text segment."""
    wm = cliches = syns = rhythm = 0
    out = segment

    if strip_watermarks:
        out, wm = _strip_watermarks(out)

    if replace_cliches and not word_count_parity:
        out, cliches = _replace_phrases(out, intensity)

    out, syns = _swap_synonyms(out, register, intensity, word_count_parity)

    if vary_rhythm and not word_count_parity:
        out, rhythm = _vary_rhythm(out, register, intensity)

    # Fix a/an indefinite articles after synonym swaps (e.g. "an serious" -> "a serious")
    out = re.sub(r"\b(a)\s+([aeiouAEIOU][a-zA-Z]*)\b", lambda m: ("An" if m.group(1).isupper() else "an") + " " + m.group(2), out)
    out = re.sub(r"\b(an)\s+([bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ][a-zA-Z]*)\b", lambda m: ("A" if m.group(1) == "An" else "a") + " " + m.group(2), out)

    return out, wm, cliches, syns, rhythm


def humanize_text(
    text: str,
    register: str = "academic",
    intensity: int = 75,
    strip_watermarks: bool = True,
    replace_cliches: bool = True,
    vary_rhythm: bool = True,
    word_count_parity: bool = False,
) -> HumanizeResult:
    """Humanize input text while protecting code blocks, LaTeX math, URLs, and citations."""
    t0 = time.perf_counter()
    register = register.lower().strip()
    if register not in REGISTER_OVERRIDES:
        register = "academic"
    intensity = max(0, min(100, int(intensity)))

    words_in = len(text.split())
    burst_before = _sentence_burstiness(text)

    tokens = PROTECTED_SPAN_RE.split(text)
    out_parts: List[str] = []
    total_wm = total_cliches = total_syns = total_rhythm = 0

    for idx, tok in enumerate(tokens):
        if not tok:
            continue
        if idx % 2 == 1:
            out_parts.append(tok)
        else:
            transformed, wm, cl, sy, rh = _transform_plain_segment(
                tok,
                register=register,
                intensity=intensity,
                strip_watermarks=strip_watermarks,
                replace_cliches=replace_cliches,
                vary_rhythm=vary_rhythm,
                word_count_parity=word_count_parity,
            )
            out_parts.append(transformed)
            total_wm += wm
            total_cliches += cl
            total_syns += sy
            total_rhythm += rh

    final_text = "".join(out_parts)
    words_out = len(final_text.split())
    burst_after = _sentence_burstiness(final_text)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return HumanizeResult(
        text=final_text,
        words_in=words_in,
        words_out=words_out,
        watermarks_removed=total_wm,
        cliches_replaced=total_cliches,
        synonyms_swapped=total_syns,
        sentences_restructured=total_rhythm,
        burstiness_before=burst_before,
        burstiness_after=burst_after,
        elapsed_ms=elapsed_ms,
    )


def humanize_docx(
    file_bytes: bytes,
    register: str = "academic",
    intensity: int = 75,
    strip_watermarks: bool = True,
    replace_cliches: bool = True,
    vary_rhythm: bool = True,
    word_count_parity: bool = False,
) -> Tuple[bytes, HumanizeResult]:
    """Humanize a .docx file in-place, preserving formatting, styles, and tables."""
    t0 = time.perf_counter()
    doc = Document(io.BytesIO(file_bytes))

    agg = {
        "words_in": 0,
        "words_out": 0,
        "wm": 0,
        "cliches": 0,
        "syns": 0,
        "rhythm": 0,
    }
    all_before: List[str] = []
    all_after: List[str] = []

    def _process_paragraph(para) -> None:
        if not para.text.strip():
            return
        all_before.append(para.text)
        for run in para.runs:
            if not run.text or not run.text.strip():
                continue
            res = humanize_text(
                run.text,
                register=register,
                intensity=intensity,
                strip_watermarks=strip_watermarks,
                replace_cliches=replace_cliches,
                vary_rhythm=vary_rhythm,
                word_count_parity=word_count_parity,
            )
            run.text = res.text
            agg["words_in"] += res.words_in
            agg["words_out"] += res.words_out
            agg["wm"] += res.watermarks_removed
            agg["cliches"] += res.cliches_replaced
            agg["syns"] += res.synonyms_swapped
            agg["rhythm"] += res.sentences_restructured
        all_after.append(para.text)

    for para in doc.paragraphs:
        _process_paragraph(para)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    _process_paragraph(para)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    summary = HumanizeResult(
        text="\n\n".join(all_after),
        words_in=agg["words_in"],
        words_out=agg["words_out"],
        watermarks_removed=agg["wm"],
        cliches_replaced=agg["cliches"],
        synonyms_swapped=agg["syns"],
        sentences_restructured=agg["rhythm"],
        burstiness_before=_sentence_burstiness(" ".join(all_before)),
        burstiness_after=_sentence_burstiness(" ".join(all_after)),
        elapsed_ms=elapsed_ms,
    )
    return buf.read(), summary
