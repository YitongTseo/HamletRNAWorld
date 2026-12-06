"""Local, key-free judge: grammatical eating + semantic relatedness.

Selected with WORMLET_JUDGE_BACKEND=local. No network, no API key, no model
download — it reuses two deterministic pieces the repo already has:

  coherence  <- server/pos_grammar.py, the interpolated POS trigram estimated
                from the corpus itself. Each eaten word is scored by how well
                its tag fits the two words eaten before it (max-normalised to
                [0,1], so the most grammatical continuation scores 1.0).
                History resets at sentence punctuation (. ! ?), so a worm can
                start a fresh sentence without being punished for it. The
                window mean is multiplied by the share of DISTINCT words, so
                "the king the king the king" can't farm a grammatical loop.
                The worm already SMELLS this same grammar on its PC11 channel,
                so the reward is aligned with a sense it has.

  emotional  <- the mean-centred nomic cosine from pos_scorers.score_semantic.
                Mean over adjacent DISTINCT word pairs of clip(cos / SEM_FULL,
                0, 1): related neighbours (king-queen ~0.52, death-grave
                ~0.47) score high, random pairs (~0.0) score low. The field
                keeps the name `emotional` only so ScoredWindow, fitness(),
                the viewer and the gardener need no changes — it measures
                MEANING, not feeling, and is recorded as such in provenance.

WHY NOT "a cheap stand-in for Haiku"
    Calibrated 2026-12-06 against 58,921 Haiku-rated windows from gens
    150-199: no mechanical feature tried (trigram fit, valid-bigram share,
    longest grammatical run, adjacent/all-pairs semantic cohesion, distinct
    share, content-word share, rarity) reaches |Spearman rho| 0.1 with
    Haiku's scores; a hand-written emotion lexicon managed 0.14. So this is a
    DIFFERENT OBJECTIVE, not an approximation of the old one. Fitness values
    judged locally must never be compared with Haiku-judged generations as if
    they were one critic — judge_description() records "local:<version>" in
    every generation's metadata so the splice is visible.

Scores land on the same 1-100 integer scale as the LLM judge so fitness()
(GAMMA, EMOTIONAL_WEIGHT, FITNESS_WINDOW_FLOOR) applies unchanged.
"""
from __future__ import annotations

import os
import re

VERSION = "grammar-semantic-v1"

# Cosine (mean-centred nomic) at which an adjacent pair earns full meaning
# credit. Matches pos_scorers.SEM_THRESHOLD's "clearly related" cut.
SEM_FULL = float(os.environ.get("WORMLET_LOCAL_SEM_FULL", "0.30"))

_WORD_RE = re.compile(r"[A-Za-z]")
_SENTENCE_END = frozenset({".", "!", "?"})


def _is_word(tok: str) -> bool:
    return bool(_WORD_RE.search(tok))


def _to_score(x: float) -> int:
    """[0,1] -> 1..100 integer, the LLM judge's scale."""
    return max(1, min(100, int(round(100.0 * x))))


def grammar_score(tokens: list[str], corpus: str = "hamlet") -> float:
    """Mean trigram fit of each word given the (up to) two preceding words in
    the window, times the distinct-word share. In [0,1]."""
    from server.pos_grammar import get_grammar
    g = get_grammar(corpus or "hamlet")
    history: list[str] = []     # oldest-first within the current sentence
    fits: list[float] = []
    keys: list[str] = []
    for tok in tokens:
        if not _is_word(tok):
            if tok in _SENTENCE_END:
                history = []
            continue
        fits.append(g.fit_word(tok, history[::-1][:2]))   # most-recent-first
        history.append(tok)
        keys.append(tok.lower())
    if not fits:
        return 0.0
    distinct = len(set(keys)) / len(keys)
    return (sum(fits) / len(fits)) * distinct


def semantic_score(tokens: list[str]) -> float:
    """Mean over adjacent distinct in-vocabulary word pairs of
    clip(cos / SEM_FULL, 0, 1). Punctuation/OOV are transparent, as in
    pos_scorers.score_semantic. In [0,1]; 0 if fewer than one pair."""
    from server import pos_scorers
    import numpy as np
    vecs = pos_scorers._load_sem_vectors()
    if not vecs:
        return 0.0
    prev = prev_key = None
    vals: list[float] = []
    for tok in tokens:
        key = tok.lower().strip("'").strip()
        v = vecs.get(key)
        if v is None:
            continue
        if prev is not None and key != prev_key:
            cos = float(np.dot(prev, v))
            vals.append(min(1.0, max(0.0, cos / SEM_FULL)))
        prev, prev_key = v, key
    return sum(vals) / len(vals) if vals else 0.0


def score_window(tokens: list[str], corpus: str = "hamlet") -> tuple[int, int]:
    """(emotional, coherence) on the 1-100 judge scale for one window."""
    return (_to_score(semantic_score(tokens)),
            _to_score(grammar_score(tokens, corpus)))
