"""Deterministic, POS-aware AI-to-Human text transformation engine.

Implements multi-stage stylistic and syntactic transformations:
- Invisible watermark & zero-width character purging
- Multi-word AI phrase & collocation rewriting
- POS-tagged NLTK WordNet + curated synonym swapping
- Determiner swapping & discourse marker rotation
- Transition injection & appositive parenthetical insertion
- Voice transformation, clause reordering & sentence fusion
- N-gram chain breaking, contractions & custom protected terms
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import nltk
from docx import Document
from nltk.corpus import wordnet as wn

ZERO_WIDTH_CHARS = {
    "\u200b", "\u200c", "\u200d", "\u200e", "\u200f",
    "\ufeff", "\u2060", "\u00ad", "\u034f", "\u180e",
    "\u2061", "\u2062", "\u2063", "\u2064",
}
ZERO_WIDTH_RE = re.compile("[" + "".join(re.escape(c) for c in ZERO_WIDTH_CHARS) + "]")

PROTECTED_SPAN_RE = re.compile(
    r"(```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$|https?://\S+|\\cite\{[^}]+\}|\[[0-9,\s-]+\])"
)

KEEP_WORDS = {
    "be", "is", "am", "are", "was", "were", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "not", "only", "just", "very", "also", "even", "still", "well", "more", "most",
    "less", "least", "much", "many", "such", "same", "other", "another",
    "way", "time", "year", "years", "day", "days", "part", "case", "point",
    "code", "data", "file", "files", "user", "users", "agent", "agents",
    "docker", "container", "containers", "machine", "machines", "virtual",
    "cloud", "host", "local", "system", "systems", "guide", "model",
    "artificial", "intelligence", "development", "security", "coding",
    "programming", "software", "hardware", "network", "server", "client",
    "test", "testing", "exact", "place", "spot", "isolation", "assistant", "assistants",
}

PHRASE_REPLACEMENTS: List[Tuple[str, List[str]]] = [
    (r"\bin today's fast-paced world\b", ["today", "these days", "in modern life"]),
    (r"\bin today's digital age\b", ["today", "in the digital era", "nowadays"]),
    (r"\bit is important to note that\b", ["notably,", "keep in mind that", "one thing to note:"]),
    (r"\bit is worth noting that\b", ["notably,", "interestingly,", "worth pointing out:"]),
    (r"\bit goes without saying that\b", ["clearly,", "of course,"]),
    (r"\bdelve into\b", ["explore", "dig into", "examine", "look closely at"]),
    (r"\bdelves into\b", ["explores", "digs into", "examines", "looks closely at"]),
    (r"\bdelving into\b", ["exploring", "digging into", "examining"]),
    (r"\bnavigating the complexities of\b", ["handling", "dealing with", "working through"]),
    (r"\ba testament to\b", ["proof of", "a clear sign of", "evidence of"]),
    (r"\ba tapestry of\b", ["a mix of", "a blend of", "a range of"]),
    (r"\brich tapestry\b", ["diverse mix", "wide blend"]),
    (r"\bpivotal role\b", ["key role", "central part", "major role"]),
    (r"\bplays a crucial role\b", ["matters a lot", "is central", "is essential"]),
    (r"\bplay a crucial role\b", ["matter a lot", "are central", "are essential"]),
    (r"\bunderscores the importance of\b", ["highlights why", "shows how much it matters to focus on"]),
    (r"\bunderscore the importance of\b", ["highlight why", "show how important"]),
    (r"\bfoster a sense of\b", ["build", "encourage", "create"]),
    (r"\bfostering\b", ["building", "encouraging", "supporting"]),
    (r"\bleveraging\b", ["using", "applying", "drawing on"]),
    (r"\bleverage\b", ["use", "apply", "tap into"]),
    (r"\bmultifaceted\b", ["complex", "varied", "layered"]),
    (r"\bholistic approach\b", ["broad approach", "complete view", "well-rounded method"]),
    (r"\bseamless\b", ["smooth", "effortless", "clean"]),
    (r"\bseamlessly\b", ["smoothly", "cleanly", "easily"]),
    (r"\bparadigm shift\b", ["major change", "big shift", "turning point"]),
    (r"\bgame-changer\b", ["major breakthrough", "turning point"]),
    (r"\bgroundbreaking\b", ["original", "pioneering", "new"]),
    (r"\bunlock the potential of\b", ["get more out of", "make full use of"]),
    (r"\bis changing the way\b", ["is reshaping how", "is transforming how", "is shifting how"]),
    (r"\bare changing the way\b", ["are reshaping how", "are transforming how"]),
    (r"\bcome into the picture\b", ["step in", "make a difference", "enter the mix"]),
    (r"\bcomes into the picture\b", ["steps in", "makes a difference", "enters the mix"]),
    (r"\bthis is where\b", ["that is where", "here is where", "that's the exact spot where"]),
    (r"\bwhat happens if\b", ["what if", "suppose"]),
    (r"\binstead of relying only on\b", ["rather than depending solely on", "instead of sticking just to"]),
    (r"\brelying on\b", ["depending on", "counting on", "leaning on"]),
    (r"\bcan now\b", ["are now able to", "now"]),
    (r"\bin order to\b", ["to", "so you can"]),
    (r"\bsuch as\b", ["like", "including"]),
    (r"\bas well as\b", ["along with", "and"]),
    (r"\bdue to the fact that\b", ["because", "since"]),
    (r"\ba wide range of\b", ["all kinds of", "a broad set of", "many"]),
    (r"\ba wide variety of\b", ["all sorts of", "many different"]),
    (r"\ba variety of\b", ["several", "different", "multiple"]),
    (r"\ba large number of\b", ["many", "plenty of", "lots of"]),
    (r"\bthe vast majority of\b", ["most", "nearly all"]),
    (r"\bfor the purpose of\b", ["for", "to"]),
    (r"\bin the event that\b", ["if", "whenever"]),
    (r"\bwith respect to\b", ["regarding", "about", "for"]),
    (r"\bin terms of\b", ["when it comes to", "regarding", "for"]),
    (r"\bprior to\b", ["before"]),
    (r"\bsubsequent to\b", ["after"]),
    (r"\bwithout having\b", ["with no"]),
    (r"\bhas the ability to\b", ["can"]),
    (r"\bhave the ability to\b", ["can"]),
    (r"\bis able to\b", ["can"]),
    (r"\bare able to\b", ["can"]),
    (r"\bplay a key role in\b", ["shape", "drive"]),
    (r"\bplays a key role in\b", ["shapes", "drives"]),
    (r"\bas a result of\b", ["from", "because of"]),
    (r"\bin the context of\b", ["within", "inside", "around"]),
    (r"\bmake sure\b", ["be sure", "verify", "check"]),
    (r"\bmakes sure\b", ["verifies", "checks"]),
]

DISCOURSE_ROTATIONS: List[Tuple[str, List[str]]] = [
    (r"\bHowever,\s+", ["But ", "That said, ", "Still, ", "Even so, "]),
    (r"\bTherefore,\s+", ["So, ", "And thus, ", "For that reason, "]),
    (r"\bFurthermore,\s+", ["What's more, ", "Also, ", "Beyond that, "]),
    (r"\bMoreover,\s+", ["Besides, ", "What's more, ", "Plus, "]),
    (r"\bAdditionally,\s+", ["Also, ", "On top of that, ", "Plus, "]),
    (r"\bConsequently,\s+", ["As a result, ", "So, ", "Because of that, "]),
    (r"\bNevertheless,\s+", ["Still, ", "Even so, ", "Yet "]),
    (r"\bNonetheless,\s+", ["Still, ", "Even so, ", "All the same, "]),
    (r"\bIn conclusion,\s+", ["To wrap up, ", "Ultimately, ", "In short, "]),
    (r"\bTo summarize,\s+", ["In short, ", "Briefly, ", "Overall, "]),
    (r"\bIn addition,\s+", ["Also, ", "On top of that, ", "Plus, "]),
    (r"\bFor example,\s+", ["For instance, ", "Say, ", "Take this case: "]),
    (r"\bOn the other hand,\s+", ["Then again, ", "By contrast, ", "Conversely, "]),
]

DETERMINER_SWAPS: List[Tuple[str, List[str]]] = [
    (r"\bthis\b", ["that"]),
    (r"\bthese\b", ["those"]),
    (r"\bevery\b", ["each"]),
]

TRANSITION_OPENERS = [
    "What's more,",
    "In practice,",
    "Simply put,",
    "At the same time,",
    "To be fair,",
    "In fact,",
]

APPOSITIVE_INSERTS = [
    ", broadly speaking,",
    " (in practical terms)",
    ", for the most part,",
    ", in essence,",
]

BASE_SYNONYMS: Dict[str, List[str]] = {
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
    "maintain": ["keep", "support", "sustain", "manage"],
    "maintains": ["keeps", "supports", "sustains", "manages"],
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
    "allowing": ["letting", "enabling"],
    "enable": ["allow", "help", "let"],
    "enables": ["allows", "helps", "lets"],
    "enabling": ["allowing", "helping"],
    "reduce": ["cut", "lower", "trim"],
    "reduces": ["cuts", "lowers", "trims"],
    "improve": ["boost", "refine", "upgrade"],
    "improves": ["boosts", "refines", "upgrades"],
    "contain": ["hold", "include", "house"],
    "contains": ["holds", "includes", "houses"],
    "create": ["build", "make", "form"],
    "creates": ["builds", "makes", "forms"],
    "created": ["built", "made", "formed"],
    "generate": ["produce", "create", "make"],
    "generates": ["produces", "creates", "makes"],
    "prevent": ["stop", "block", "avoid"],
    "prevents": ["stops", "blocks", "avoids"],
    "protect": ["guard", "shield", "defend"],
    "protects": ["guards", "shields", "defends"],
    "detect": ["spot", "catch", "find"],
    "detects": ["spots", "catches", "finds"],
    "identify": ["spot", "find", "pinpoint"],
    "identifies": ["spots", "finds", "pinpoints"],
    "analyze": ["examine", "study", "inspect"],
    "analyzes": ["examines", "studies", "inspects"],
    "evaluate": ["assess", "test", "judge"],
    "evaluates": ["assesses", "tests", "judges"],
    "manage": ["handle", "run", "control"],
    "manages": ["handles", "runs", "controls"],
    "handle": ["manage", "process", "deal with"],
    "handles": ["manages", "processes", "deals with"],
    "include": ["cover", "contain", "feature"],
    "includes": ["covers", "contains", "features"],
    "involve": ["require", "entail", "cover"],
    "involves": ["requires", "entails", "covers"],
    "remain": ["stay", "keep"],
    "remains": ["stays", "keeps"],
    "become": ["turn into", "grow into"],
    "becomes": ["turns into", "grows into"],
    "give": ["hand", "offer", "grant"],
    "gives": ["hands", "offers", "grants"],
    "giving": ["handing", "granting", "offering"],
    "help": ["aid", "assist", "support"],
    "helps": ["aids", "assists", "supports"],
    "helping": ["aiding", "assisting", "supporting"],
    "build": ["create", "craft", "assemble"],
    "builds": ["creates", "crafts", "assembles"],
    "write": ["draft", "author", "compose"],
    "writes": ["drafts", "authors", "composes"],
    "fix": ["repair", "resolve", "patch"],
    "fixes": ["repairs", "resolves", "patches"],
    "run": ["execute", "launch", "operate"],
    "runs": ["executes", "launches", "operates"],
    "uses": ["employs", "relies on", "runs on"],
    "using": ["employing", "applying", "running"],
    "significant": ["major", "notable", "noticeable", "substantial"],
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
    "critical": ["vital", "key", "crucial"],
    "complex": ["intricate", "involved", "layered"],
    "potential": ["possible", "likely", "emerging"],
    "typically": ["usually", "often", "normally"],
    "currently": ["now", "at present", "right now"],
    "specifically": ["in particular", "especially", "precisely"],
    "directly": ["straight", "immediately", "firsthand"],
    "different": ["distinct", "varied", "other"],
    "various": ["several", "diverse", "assorted"],
    "multiple": ["several", "many", "various"],
    "common": ["frequent", "familiar", "everyday"],
    "modern": ["current", "today's", "contemporary"],
    "powerful": ["capable", "strong", "robust"],
    "flexible": ["adaptable", "versatile", "nimble"],
    "simple": ["straightforward", "plain", "easy"],
    "properly": ["correctly", "right", "cleanly"],
    "completely": ["fully", "entirely", "totally"],
    "usually": ["often", "normally", "generally"],
    "automatically": ["on its own", "by default", "seamlessly"],
    "essentially": ["basically", "at its core", "mostly"],
    "ultimately": ["in the end", "eventually", "finally"],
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
    "capabilities": ["features", "powers", "skills"],
    "solutions": ["answers", "fixes", "options"],
    "solution": ["answer", "fix", "option"],
    "challenges": ["hurdles", "problems", "issues"],
    "challenge": ["hurdle", "problem", "issue"],
    "benefits": ["upsides", "gains", "perks"],
    "advantages": ["strengths", "pros", "edges"],
    "thereby": ["thus", "so"],
    "wherein": ["where"],
}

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
    (r"\bhave not\b", "haven't"),
    (r"\bhas not\b", "hasn't"),
    (r"\bit is\b", "it's"),
    (r"\bthat is\b", "that's"),
    (r"\bthere is\b", "there's"),
    (r"\bthey are\b", "they're"),
    (r"\bwe are\b", "we're"),
    (r"\byou are\b", "you're"),
    (r"\bwe have\b", "we've"),
    (r"\bthey have\b", "they've"),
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


def _pick(options: List[str], seed_text: str, randomize: bool) -> str:
    if len(options) == 1:
        return options[0]
    if randomize:
        return random.choice(options)
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % len(options)
    return options[idx]


def _gate(seed_text: str, threshold: int, randomize: bool) -> bool:
    if threshold >= 100:
        return True
    if threshold <= 0:
        return False
    if randomize:
        return random.randint(0, 99) < threshold
    h = int.from_bytes(hashlib.md5(seed_text.encode("utf-8")).digest()[:2], "big") % 100
    return h < threshold


def _match_case(source: str, target: str) -> str:
    if not source:
        return target
    if source.isupper() and len(source) > 1:
        return target.upper()
    if source[0].isupper():
        return target[0].upper() + target[1:]
    return target.lower()


def _sentence_burstiness(text: str) -> float:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(sentences) < 2:
        return 0.0
    lengths = [len(s.split()) for s in sentences]
    mean = sum(lengths) / len(lengths)
    variance = sum((x - mean) ** 2 for x in lengths) / len(lengths)
    return round(math.sqrt(variance), 2)


def _strip_watermarks(text: str) -> Tuple[str, int]:
    removed = len(ZERO_WIDTH_RE.findall(text))
    cleaned = ZERO_WIDTH_RE.sub("", text)
    nb_count = cleaned.count("\u00a0")
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = cleaned.replace("\u2018", "'").replace("\u2019", "'")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"')
    return cleaned, removed + nb_count


def _apply_pattern_table(
    text: str,
    table: List[Tuple[str, List[str]]],
    threshold: int,
    randomize: bool,
    protected: Set[str],
) -> Tuple[str, int]:
    if threshold <= 0:
        return text, 0
    count = 0
    out = text
    for pattern, choices in table:
        regex = re.compile(pattern, re.IGNORECASE)

        def _repl(match: re.Match) -> str:
            nonlocal count
            matched = match.group(0)
            if any(p in matched.lower() for p in protected):
                return matched
            if not _gate(f"{matched}:{match.start()}", threshold, randomize):
                return matched
            count += 1
            chosen = _pick(choices, f"{matched}:{match.start()}", randomize)
            return _match_case(matched, chosen)

        out = regex.sub(_repl, out)
    return out, count


def _wn_pos(tag: str) -> Optional[str]:
    if tag == "JJ":
        return wn.ADJ
    if tag == "RB":
        return wn.ADV
    if tag in {"VB", "VBP"}:
        return wn.VERB
    if tag == "NN":
        return wn.NOUN
    return None


def _wordnet_synonyms(word: str, wn_pos: str) -> List[str]:
    lower = word.lower()
    synsets = wn.synsets(lower, pos=wn_pos)
    if not synsets:
        return []
    candidates: List[str] = []
    for lemma in synsets[0].lemmas():
        if lemma.count() < 3:
            continue
        name = lemma.name()
        if "_" in name or "-" in name:
            continue
        if name.lower() == lower or len(name) < 3:
            continue
        if name.lower() not in candidates:
            candidates.append(name.lower())
        if len(candidates) >= 3:
            return candidates
    return candidates


def _pos_tag_words(text: str) -> Dict[int, str]:
    tokens_with_spans = [(m.group(0), m.start()) for m in re.finditer(r"\b[A-Za-z]+\b", text)]
    if not tokens_with_spans:
        return {}
    words = [w for w, _ in tokens_with_spans]
    tagged = nltk.pos_tag(words)
    return {span: tag for (_, span), (_, tag) in zip(tokens_with_spans, tagged)}


def _swap_synonyms(
    text: str,
    register: str,
    intensity: int,
    word_count_parity: bool,
    randomize: bool,
    protected: Set[str],
) -> Tuple[str, int]:
    if intensity <= 0:
        return text, 0
    vocab = _build_vocab(register)
    pos_map = _pos_tag_words(text)
    swaps = 0
    eff_intensity = min(100, int(intensity * 1.15))

    def _word_repl(match: re.Match) -> str:
        nonlocal swaps
        word = match.group(0)
        lower = word.lower()
        start = match.start()

        if lower in protected:
            return word

        if lower in vocab:
            candidates = vocab[lower]
            if word_count_parity:
                candidates = [c for c in candidates if len(c.split()) == 1]
                if not candidates:
                    return word
            if not _gate(f"{lower}:{start}", eff_intensity, randomize):
                return word
            swaps += 1
            chosen = _pick(candidates, f"{lower}:{start}", randomize)
            return _match_case(word, chosen)

        if len(word) < 4 or lower in KEEP_WORDS:
            return word
        tag = pos_map.get(start, "")
        if tag in {"NNP", "NNPS"}:
            return word
        if word[0].isupper() and start > 0 and text[start - 1] not in ".!?\n":
            return word
        wn_pos = _wn_pos(tag)
        if not wn_pos:
            return word

        wn_cands = _wordnet_synonyms(word, wn_pos)
        if not wn_cands:
            return word

        if not _gate(f"wn:{lower}:{start}", min(85, intensity), randomize):
            return word
        swaps += 1
        chosen = _pick(wn_cands, f"wn:{lower}:{start}", randomize)
        return _match_case(word, chosen)

    out = re.sub(r"\b[A-Za-z]+\b", _word_repl, text)
    return out, swaps


def _apply_voice_and_structure(
    text: str,
    intensity: int,
    voice_transformations: bool,
    clause_reorder: bool,
    sentence_fusion: bool,
    transition_injection: bool,
    appositive_insertion: bool,
    ngram_breaking: bool,
    randomize: bool,
) -> Tuple[str, int]:
    """Apply syntactic restructuring, voice shifts, transition injection, and appositives."""
    restructured = 0
    out = text

    # 1. Clause Reordering (fronting/inverting adverbial clauses)
    if clause_reorder and intensity >= 55:
        for pat, conj in [
            (r"\bInstead of ([^,\n]{12,75}),\s+([A-Z][a-z]+)\s+([^.!?\n]{15,95})\.", "rather than"),
            (r"\bWhen ([^,\n]{12,70}),\s+([A-Z][a-z]+)\s+([^.!?\n]{15,95})\.", "whenever"),
            (r"\bBecause ([^,\n]{12,70}),\s+([A-Z][a-z]+)\s+([^.!?\n]{15,95})\.", "since"),
        ]:
            regex = re.compile(pat)
            def _inv(m: re.Match, c: str = conj) -> str:
                nonlocal restructured
                restructured += 1
                x = m.group(1)[0].lower() + m.group(1)[1:]
                return f"{m.group(2)} {m.group(3)} {c} {x}."
            out = regex.sub(_inv, out)

    # 2. Voice Transformations (active modal -> passive-like shift on common patterns)
    if voice_transformations and intensity >= 65:
        voice_re = re.compile(r"\bThey can (write|build|run|create|handle|manage)\s+([a-z]{3,20})([,.])")
        past_map = {
            "write": "written", "build": "built", "run": "run",
            "create": "created", "handle": "handled", "manage": "managed",
        }
        def _v_repl(m: re.Match) -> str:
            nonlocal restructured
            restructured += 1
            verb = past_map.get(m.group(1).lower(), m.group(1))
            obj = m.group(2)
            return f"{obj[0].upper() + obj[1:]} can be {verb} by them{m.group(3)}"
        out = voice_re.sub(_v_repl, out)

    # 3. N-Gram Chain Breaking (split semicolons & predictable subordinate clauses)
    if ngram_breaking and intensity >= 45:
        em_dash_re = re.compile(r"\s*—\s*")
        if em_dash_re.search(out):
            out = em_dash_re.sub(lambda m: _pick([", ", " - "], str(m.start()), randomize), out)
            restructured += 1

        semi_re = re.compile(r";\s+(?=[a-z])")
        parts = semi_re.split(out)
        if len(parts) > 1:
            rebuilt = [parts[0]]
            for p in parts[1:]:
                restructured += 1
                rebuilt.append(p[0].upper() + p[1:] if p else p)
            out = ". ".join(rebuilt)

        for pat, lead in [
            (r"([^.!?\n]{30,}),\s+which\s+([a-z])", "That "),
            (r"([^.!?\n]{30,})\s+so that\s+([a-z])", "That way, "),
            (r"([^.!?\n]{30,}),\s+allowing\s+([a-z])", "This lets "),
            (r"([^.!?\n]{30,}),\s+enabling\s+([a-z])", "This lets "),
        ]:
            regex = re.compile(pat)
            def _sp(m: re.Match, prefix: str = lead) -> str:
                nonlocal restructured
                restructured += 1
                return f"{m.group(1)}. {prefix}{m.group(2)}"
            out = regex.sub(_sp, out)

    # 4. Sentence Fusion (combine short adjacent sentences < 55 chars)
    if sentence_fusion and intensity >= 60:
        fuse_re = re.compile(r"([A-Z][^.!?]{12,55})\.\s+([A-Z][a-z]+\s+[^.!?]{12,55})\.")
        def _fuse(m: re.Match) -> str:
            nonlocal restructured
            if not _gate(f"fuse:{m.start()}", 45, randomize):
                return m.group(0)
            restructured += 1
            second = m.group(2)[0].lower() + m.group(2)[1:]
            return f"{m.group(1)}, and {second}."
        out = fuse_re.sub(_fuse, out)

    # 5. Transition Injection & Appositive Insertion (paragraph-level)
    if transition_injection or appositive_insertion:
        lines = out.split("\n")
        new_lines: List[str] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            # Never inject into Markdown headings, lists, or short lines
            if not stripped or stripped.startswith(("#", "-", "*", ">", "|")) or len(stripped) < 60:
                new_lines.append(line)
                continue

            if transition_injection and intensity >= 60 and _gate(f"tr:{idx}:{stripped[:12]}", 38, randomize):
                opener = _pick(TRANSITION_OPENERS, f"tr:{idx}", randomize)
                # Only prepend if not already starting with a transition
                if not any(stripped.startswith(o.split(",")[0]) for o in TRANSITION_OPENERS):
                    restructured += 1
                    # Keep proper noun / acronym capitalization, lowercase ordinary starters
                    first_word = stripped.split()[0]
                    if first_word.lower() not in {"ai", "docker", "claude", "openai", "github", "i"} and not first_word.isupper():
                        stripped = stripped[0].lower() + stripped[1:]
                    stripped = f"{opener} {stripped}"

            if appositive_insertion and intensity >= 65 and _gate(f"app:{idx}:{stripped[:12]}", 35, randomize):
                app = _pick(APPOSITIVE_INSERTS, f"app:{idx}", randomize)
                m = re.search(r"\b(can|will|is|are)\s+([a-z]{3,15})\b", stripped)
                if m and app.strip(" ,()") not in stripped:
                    restructured += 1
                    pos = m.end(1)
                    stripped = stripped[:pos] + app + stripped[pos:]

            new_lines.append(stripped)
        out = "\n".join(new_lines)

    return out, restructured


def _apply_contractions(text: str, register: str, intensity: int) -> Tuple[str, int]:
    if not ((register in {"editorial", "business", "casual"} and intensity >= 30) or intensity >= 85):
        return text, 0
    count = 0
    out = text
    for pat, repl in CONTRACTIONS:
        regex = re.compile(pat, re.IGNORECASE)
        def _c_repl(m: re.Match) -> str:
            nonlocal count
            count += 1
            return _match_case(m.group(0), repl)
        out = regex.sub(_c_repl, out)
    return out, count


def _fix_articles(text: str) -> str:
    out = re.sub(
        r"\b(a)\s+([aeiouAEIOU][a-zA-Z]*)\b",
        lambda m: ("An" if m.group(1) == "A" else "an") + " " + m.group(2),
        text,
    )
    out = re.sub(
        r"\b(an)\s+([bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ][a-zA-Z]*)\b",
        lambda m: ("A" if m.group(1) == "An" else "a") + " " + m.group(2),
        text,
    )
    return out


def _gemini_rewrite(text: str, register: str, api_key: str, protected_terms: Optional[List[str]] = None) -> str:
    """Rewrite text using Gemini with a high-burstiness, anti-AI-footprint prompt."""
    protected_note = ""
    if protected_terms:
        protected_note = f" Never alter these exact terms: {', '.join(protected_terms)}."

    system_prompt = (
        f"You are a human editor rewriting a draft in a natural {register} tone. "
        "Your goal is to make the writing sound genuinely human-written, NOT like an AI.\n"
        "Strict rules:\n"
        "1. Preserve all facts, technical accuracy, Markdown headings (#, ##), bold (**...**), inline code (`...`), code blocks, URLs, and LaTeX math ($...$) exactly.\n"
        "2. Vary sentence length aggressively (burstiness): mix short 5-9 word punchy sentences with longer 18-26 word explanations.\n"
        "3. Restructure sentences from scratch—do NOT keep the same clause order or word-for-word phrasing.\n"
        "4. Use natural contractions (it's, don't, can't, that's) unless the tone is strictly academic.\n"
        "5. NEVER use AI clichés or stiff transitions: delve, tapestry, leverage, crucial, pivotal, comprehensive, seamless, foster, testament, moreover, furthermore, additionally, consequently, in today's fast-paced world, it is important to note.\n"
        "6. Output ONLY the rewritten text—no intro, no commentary, no quotes."
        f"{protected_note}"
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key.strip()}"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {
            "temperature": 1.05,
            "topP": 0.95,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates") or []
        if not candidates:
            raise ValueError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        rewritten = "".join(p.get("text", "") for p in parts).strip()
        if not rewritten:
            raise ValueError("Gemini returned empty text.")
        return rewritten
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Gemini API error ({exc.code}): {err_body[:300]}") from exc


def humanize_text(
    text: str,
    register: str = "academic",
    intensity: int = 85,
    strip_watermarks: bool = True,
    replace_cliches: bool = True,
    vary_rhythm: bool = True,
    word_count_parity: bool = False,
    synonym_swapping: bool = True,
    phrase_rewriting: bool = True,
    determiner_swapping: bool = True,
    voice_transformations: bool = True,
    sentence_fusion: bool = True,
    transition_injection: bool = True,
    clause_reorder: bool = True,
    appositive_insertion: bool = True,
    discourse_rotation: bool = True,
    contractions_swapping: bool = True,
    ngram_breaking: bool = True,
    randomize_alignment: bool = False,
    protected_terms: Optional[List[str]] = None,
    use_gemini: bool = False,
    gemini_api_key: Optional[str] = None,
) -> HumanizeResult:
    """Humanize input text while protecting code blocks, LaTeX math, URLs, citations, and custom terms."""
    t0 = time.perf_counter()
    register = register.lower().strip()
    if register not in REGISTER_OVERRIDES:
        register = "academic"
    intensity = max(0, min(100, int(intensity)))
    protected = {t.strip().lower() for t in (protected_terms or []) if t.strip()}

    words_in = len(text.split())
    burst_before = _sentence_burstiness(text)

    working_text = text
    effective_key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if use_gemini and not word_count_parity:
        if not effective_key:
            raise ValueError("Gemini API key is required when AI Deep Rewrite is enabled.")
        working_text = _gemini_rewrite(working_text, register=register, api_key=effective_key, protected_terms=protected_terms)

    tokens = PROTECTED_SPAN_RE.split(working_text)
    out_parts: List[str] = []
    total_wm = total_cliches = total_syns = total_rhythm = 0

    for idx, tok in enumerate(tokens):
        if not tok:
            continue
        if idx % 2 == 1:
            out_parts.append(tok)
            continue

        out = tok
        if strip_watermarks:
            out, wm = _strip_watermarks(out)
            total_wm += wm

        if not word_count_parity:
            if replace_cliches and phrase_rewriting:
                out, cl = _apply_pattern_table(out, PHRASE_REPLACEMENTS, min(100, int(intensity * 1.15)), randomize_alignment, protected)
                total_cliches += cl
            if discourse_rotation:
                out, dr = _apply_pattern_table(out, DISCOURSE_ROTATIONS, min(100, int(intensity * 1.1)), randomize_alignment, protected)
                total_cliches += dr
            if determiner_swapping:
                out, det = _apply_pattern_table(out, DETERMINER_SWAPS, min(75, intensity), randomize_alignment, protected)
                total_syns += det

        if synonym_swapping:
            out, sy = _swap_synonyms(out, register, intensity, word_count_parity, randomize_alignment, protected)
            total_syns += sy

        if vary_rhythm and not word_count_parity:
            out, rh = _apply_voice_and_structure(
                out,
                intensity=intensity,
                voice_transformations=voice_transformations,
                clause_reorder=clause_reorder,
                sentence_fusion=sentence_fusion,
                transition_injection=transition_injection,
                appositive_insertion=appositive_insertion,
                ngram_breaking=ngram_breaking,
                randomize=randomize_alignment,
            )
            total_rhythm += rh
            if contractions_swapping:
                out, cc = _apply_contractions(out, register, intensity)
                total_rhythm += cc

        out = _fix_articles(out)
        out_parts.append(out)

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
    intensity: int = 85,
    strip_watermarks: bool = True,
    replace_cliches: bool = True,
    vary_rhythm: bool = True,
    word_count_parity: bool = False,
    protected_terms: Optional[List[str]] = None,
) -> Tuple[bytes, HumanizeResult]:
    """Humanize a .docx file in-place, preserving formatting, styles, and tables."""
    t0 = time.perf_counter()
    doc = Document(io.BytesIO(file_bytes))

    agg = {"words_in": 0, "words_out": 0, "wm": 0, "cliches": 0, "syns": 0, "rhythm": 0}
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
                protected_terms=protected_terms,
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
