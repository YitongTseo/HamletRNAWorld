"""FastAPI server for v7.

Runs N worms headless at 60 Hz. Each worm has its own World, its own seed,
and its own poem file. Three viewer pages:
- /            : grid of thumbnails (lightweight overview, 10 Hz)
- /focus/<n>   : full v5-style detail view for one worm (60 Hz)
- /poems       : side-by-side columns, streamed live

Public visitors can subscribe to any of the read-only feeds. The /debug/*
routes (pause, reset, set_head, add_food) require a Bearer token from the
WORMLET_DEBUG_SECRET env var.
"""
from __future__ import annotations

import asyncio
import collections
import gc
import json
import logging
import os
import resource
import secrets
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

LOG = logging.getLogger("wormlet")
if not LOG.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    LOG.addHandler(_h)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False

from fastapi import (
    Depends, FastAPI, Header, HTTPException, Request, WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from server import ui_variant
from sim.connectome import (
    MUSCLE_PREFIXES, FOOD_SENSE_NEURONS, NOSE_TOUCH_NEURONS, HUNGER_NEURONS,
    SENSORY_NEURONS, CHEMOSENSORY_NEURONS, MOTOR_NEURONS,
)
from corpus.hamlet import get_sentences
from sim.world import World, BODY_TICK_HZ, LIVE_WORLDS

from server.orchestrator import (
    load_worms, load_flasks, attach_flask_model, drain_and_persist, reset_worm,
    corpus_for_flask_name, Worm,
)
from server.worm_group import WormGroup
from server import flask_embedder as flask_emb
from server import embedding
from sim.flask_body import build_flask_body
from server import generations as gens_mod
from server.generations import (
    GenerationProgress, GenerationState, run_generation_rollover,
    run_experiment_rollover,
    PHASE_RUNNING, PHASE_CORPUS_DRAINING,
)
from server import experiments

# Experiment mode (WORMLET_EXPERIMENT_MODE=words|nouns|adj_noun|pos_chain)
# replaces the prod judge+commit path with a deterministic POS-tagger scorer
# and local-only storage. Set at import time so the rest of this module can
# branch off it without re-reading the env each time.
EXPERIMENT = experiments.current()
if EXPERIMENT is not None:
    # Force passage to the experiment's setting unless the user override
    # is already there (lets you debug an experiment against the full play).
    os.environ.setdefault("WORMLET_PASSAGE", EXPERIMENT.passage)
    # Sim experiments don't commit to git; default the kill switch off.
    os.environ.setdefault("WORMLET_GIT_COMMIT", "0")
    # World reads this env var directly to decide whether the text_scroller
    # loops (default) or runs once (generations mode). Experiments need
    # one-shot scrolling so the corpus_exhausted flag actually fires.
    os.environ.setdefault("WORMLET_GENERATIONS_ENABLED", "1")

V6_ROOT = Path(__file__).resolve().parent.parent
# Default variant's tree. Page routes go through ui_variant.page()
# instead; this stays for non-page readers of the viewer dir.
VIEWER_DIR = ui_variant.dir_for(ui_variant.DEFAULT)

TICK_HZ = 60
TICK_DT = 1.0 / TICK_HZ
OVERVIEW_EVERY = 6  # 60/6 = 10 Hz overview broadcasts

# Process-wide state, populated in lifespan().
# When generations are enabled, FLASKS holds the 4 WormGroup containers and
# WORMS is a flattened view across all flasks (for convenience). When
# disabled, FLASKS is empty and WORMS is the legacy single-group lineup.
FLASKS: list[WormGroup] = []
WORMS: list[Worm] = []
WORM_BY_KEY: dict[tuple[str, str], Worm] = {}  # (flask_name, worm_name) → Worm
OVERVIEW_CLIENTS: set[WebSocket] = set()
# Focus subscribers keyed by "flask/worm" so different flasks' Alices don't collide.
FOCUS_CLIENTS: dict[str, set[WebSocket]] = {}
POEM_CLIENTS: set[WebSocket] = set()

_STARTED_AT: float = time.monotonic()
_LAST_TICK_AT: float = time.monotonic()  # updated each sim_loop iteration; read by /healthz

# Generational evolution state. Off by default for backward compat — set
# WORMLET_GENERATIONS_ENABLED=1 in /home/web/.wormlet.env to turn it on.
# Experiment mode implies generations enabled with a 1-flask layout.
GENERATIONS_ENABLED: bool = (
    EXPERIMENT is not None
    or os.environ.get("WORMLET_GENERATIONS_ENABLED", "0") == "1"
)
N_FLASKS: int = int(os.environ.get("WORMLET_N_FLASKS", "1" if EXPERIMENT is not None else "4"))
N_WORMS_PER_FLASK: int = int(os.environ.get("WORMLET_N_WORMS_PER_FLASK", "10"))

# v7.1: each flask evolves its OWN embedder independently (no cross-process
# coordination). WORMLET_EMBEDDING_SEED is the base seed; flask i uses
# base + i so the flasks diverge. Set a distinct base per poetry process so all
# 8 flasks across the 4 processes start from distinct embedders.
EMBEDDING_SEED: int = int(os.environ.get("WORMLET_EMBEDDING_SEED", "0"))

GENERATION_PROGRESS = GenerationProgress()
GENERATION_GRACE_S = 3.0           # seconds after corpus exhausts before scoring fires

# Sentinel the external systemd healthcheck checks for: while it exists, the
# watchdog skips probing/restarting (a rollover is intentionally busy). Lives
# in the systemd RuntimeDirectory (/run/wormlet, tmpfs) so it can never
# survive a process death and wedge the watchdog off permanently.
ROLLOVER_LOCK = Path(os.environ.get("WORMLET_RUNTIME_DIR", "/run/wormlet")) / "rollover.lock"


def _set_rollover_lock(active: bool) -> None:
    """Create/remove the rollover sentinel. Best-effort: in dev (no writable
    /run/wormlet) this silently no-ops, which just means the watchdog stays
    naive — acceptable, since dev doesn't run the watchdog."""
    try:
        if active:
            ROLLOVER_LOCK.parent.mkdir(parents=True, exist_ok=True)
            ROLLOVER_LOCK.write_text(str(os.getpid()))
        else:
            ROLLOVER_LOCK.unlink(missing_ok=True)
    except Exception:
        LOG.debug("rollover lock %s failed (non-fatal)",
                  "set" if active else "clear", exc_info=True)


# How often (wall seconds) sim_loop snapshots each worm's corpus position to
# disk. Bounds how much in-generation progress a restart can lose. Cheap
# (small JSON per worm), so a minute is comfortably conservative.
CHECKPOINT_INTERVAL_S = float(os.environ.get("WORMLET_CHECKPOINT_INTERVAL_S", "60"))


def _checkpoint_path(worm) -> Path:
    return worm.poem_path.parent / "checkpoint.json"


def _write_checkpoint(worm, generation: int) -> None:
    """Persist a worm's mid-generation corpus progress (Approach C). Atomic
    temp+rename so a crash mid-write never leaves a half-file. Best-effort:
    a write failure must never break the sim loop."""
    try:
        data = {
            "version": 1,
            "generation": generation,
            "tick_count": worm.world.tick_count,
            "word_count": worm.word_count,
            "scroller": worm.world.text_scroller.snapshot(),
        }
        # Lifelike biology (satiety + learned deltas) rides along so a
        # restart doesn't cost the worm its within-life learning. Absent
        # when the features are off; old checkpoints without it restore fine.
        ll = worm.world.lifelike_checkpoint()
        if ll is not None:
            data["lifelike"] = ll
        path = _checkpoint_path(worm)
        tmp = path.with_name("checkpoint.json.tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(path)
    except Exception:
        LOG.exception("checkpoint write failed for %s", getattr(worm, "name", "?"))


def _delete_checkpoint(worm) -> None:
    try:
        _checkpoint_path(worm).unlink(missing_ok=True)
    except Exception:
        LOG.debug("checkpoint delete failed for %s", getattr(worm, "name", "?"),
                  exc_info=True)


def _log_death(flask_name: str, worm) -> None:
    """Append a post-mortem record to <data>/flasks/<flask>/deaths.jsonl and
    mirror the headline to the server log. The sim is wallclock-free, so the
    World only captures deterministic facts (death tick, last-meal tick,
    position) in death_record; everything else a diagnosis needs — poem size,
    last meals, the evolved learning-rule genes, and how much of the
    plasticity budget was saturated — is frozen on the corpse and read here.
    Motivating case: two worms starved with nothing on disk but
    dead=true, and the process log is root-only. Best-effort like checkpoints:
    never breaks the sim loop. The 'logged' flag rides the death_record into
    the checkpoint so a restart doesn't duplicate the entry (worst case: one
    dupe if we die within a checkpoint interval of the worm)."""
    try:
        w = worm.world
        # The sim_loop guard guarantees death_record is present here.
        dr = w.death_record
        flask = _find_flask(flask_name)  # None in legacy mode -> gen 0
        gen = flask.state.generation if flask and flask.state else 0
        rec = {
            # UTC Z, same stamp format as gardener/board_publish/status.
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "flask": flask_name,
            "worm": worm.name,
            "generation": gen,
            **{k: v for k, v in dr.items() if k != "logged"},
            "starved_s": round(dr["starved_ticks"] / BODY_TICK_HZ, 1),
            "word_count": worm.word_count,
            "recent_eaten": list(w._recent_eaten[:10]),
            "lifelike_params": {k: round(v, 4) for k, v in w.lifelike_params.items()},
            "plasticity": w.brain.plasticity_stats(),
        }
        # poem_path-relative rather than FLASKS_DIR/<name>: in legacy mode
        # ("default") no flask dir exists, but the worm dir always does.
        deaths_path = worm.poem_path.parent.parent / "deaths.jsonl"
        with open(deaths_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        dr["logged"] = True
        LOG.info(
            "death: %s/%s gen=%d tick=%s — starved %.0fs after last meal; "
            "words=%d, plasticity capped=%d/%d edges",
            flask_name, worm.name, gen, rec["died_at_tick"],
            rec["starved_s"], worm.word_count,
            rec["plasticity"]["capped"], rec["plasticity"]["edges"])
    except Exception:
        LOG.exception("death log failed for %s/%s", flask_name,
                      getattr(worm, "name", "?"))


def _reset_worm_poem(worm) -> None:
    """Truncate a worm's poem and zero its counters — used when no valid
    checkpoint exists, so the generation genuinely starts from word 0.
    Mirrors the poem reset in _respawn_flask."""
    try:
        worm.poem_file.close()
    except Exception:
        pass
    worm.poem_path.write_text("")
    worm.poem_file = open(worm.poem_path, "a", buffering=1)
    worm.word_count = 0
    worm.recent_words = []


def _usable_checkpoint(worm, generation: int) -> dict | None:
    """This worm's checkpoint if it can resume from it, else None.

    Reads and validates only — nothing is mutated, because the decision is
    taken for the whole process at once (see _restore_or_reset_all)."""
    # Window-per-generation corpora (corpus.library.EPOCH_LINES) need the
    # generation before anything else: load_flasks built the world without
    # it (GenerationState loads later), and the checkpoint's sentence index
    # is relative to this generation's window.
    worm.world.set_corpus_epoch(generation)
    path = _checkpoint_path(worm)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except Exception:
        LOG.exception("checkpoint unreadable for %s", worm.poem_path.parent)
        return None
    if data.get("generation") != generation or "scroller" not in data:
        LOG.info("stale checkpoint for %s (ckpt gen=%r, now gen=%d)",
                 worm.poem_path.parent, data.get("generation"), generation)
        return None
    if not worm.world.text_scroller.can_restore(data["scroller"]):
        LOG.info("checkpoint for %s predates the current corpus window",
                 worm.poem_path.parent)
        return None
    return data


def _restore_or_reset_all(flasks) -> None:
    """Startup recovery for EVERY worm in this process, all or nothing.

    Per worm the rule is the old one: a checkpoint from THIS generation
    resumes the scroll position and keeps the poem; anything else discards
    the partial poem and restarts the generation cleanly.

    The all-or-nothing part is what stops flasks desyncing. Rollover is a
    JOINT barrier across the flasks in a process, so they only roll over when
    the last one exhausts its corpus. A flask that restarts its pass while
    its siblings resume theirs at 95% leaves those siblings sitting on an
    empty dish for the remaining hour-and-a-half — and with hunger on, an
    empty dish is death in ~13 minutes (SATIETY_DECAY_PER_TICK).

    That is not hypothetical: on 2026-08-16 the beowulf flask correctly
    rejected a checkpoint written against the pre-window corpus, restarted
    its pass alone, and killed four worms in the hamlet and daodejing flasks
    before the barrier came round. Restarting all three costs the partial
    poems of one generation; desyncing costs the worms."""
    pairs = [(w, f.state.generation if f.state else 0)
             for f in flasks for w in f.worms]
    usable = {id(w): _usable_checkpoint(w, gen) for w, gen in pairs}
    if all(usable.values()) and pairs:
        for w, gen in pairs:
            try:
                w.world.text_scroller.restore(usable[id(w)]["scroller"])
                w.world.restore_lifelike(usable[id(w)].get("lifelike"))
            except Exception:
                # A restore that throws AFTER others succeeded would leave the
                # process half-resumed — the desync this function exists to
                # prevent. Drop everyone back to a fresh generation instead.
                LOG.exception("checkpoint restore failed for %s; restarting the "
                              "generation for every flask", w.poem_path.parent)
                break
        else:
            LOG.info("restored mid-gen checkpoints for all %d worms", len(pairs))
            return
    else:
        n_missing = sum(1 for v in usable.values() if v is None)
        LOG.info("%d/%d worms have no usable checkpoint; restarting the "
                 "generation for every flask (joint rollover barrier)",
                 n_missing, len(pairs))
    for w, _ in pairs:
        w.world.restart_pass()      # dish back to line 0, like the poem
        _reset_worm_poem(w)
        _delete_checkpoint(w)


def _focus_key(flask: str, worm: str) -> str:
    return f"{flask}/{worm}"


def _find_worm(flask: str, worm: str) -> Worm | None:
    """Exact name first, then the hyphen-slug form: the overview links
    'dowager cixi' as /focus/flask_1/dowager-cixi so URLs carry no literal
    spaces. Exact-first means a name that genuinely contains hyphens is
    never mis-resolved."""
    w = WORM_BY_KEY.get((flask, worm))
    if w is None and "-" in worm:
        w = WORM_BY_KEY.get((flask, worm.replace("-", " ")))
    return w


def _find_flask(name: str) -> WormGroup | None:
    for f in FLASKS:
        if f.name == name:
            return f
    return None


def _ensure_debug_secret() -> str:
    s = os.environ.get("WORMLET_DEBUG_SECRET")
    if s:
        return s
    generated = secrets.token_urlsafe(24)
    os.environ["WORMLET_DEBUG_SECRET"] = generated
    print(f"\n[WORMLET] No WORMLET_DEBUG_SECRET set; generated for this session:\n    {generated}\n")
    return generated


def require_debug(authorization: str | None = Header(default=None),
                  token: str | None = None) -> None:
    """Verify Bearer token. Accepts Authorization: Bearer <token> or ?token=."""
    expected = os.environ.get("WORMLET_DEBUG_SECRET", "")
    if not expected:
        raise HTTPException(status_code=500, detail="debug secret not set")
    presented = None
    if authorization and authorization.lower().startswith("bearer "):
        presented = authorization[7:].strip()
    elif token:
        presented = token.strip()
    if not presented or not secrets.compare_digest(presented, expected):
        raise HTTPException(status_code=401, detail="bad debug token")


def _compact_midline(midline: list[tuple[float, float]], n: int = 24) -> list[list[float]]:
    if not midline:
        return []
    if len(midline) <= n:
        return [[round(x, 1), round(y, 1)] for x, y in midline]
    step = (len(midline) - 1) / (n - 1)
    out = []
    for i in range(n):
        x, y = midline[round(i * step)]
        out.append([round(x, 1), round(y, 1)])
    return out


def _worm_overview_dict(w: Worm, flask_name: str) -> dict:
    return {
        "flask": flask_name,
        "name": w.name,
        "head": [round(w.world.worm.target_x, 1),
                 round(w.world.worm.target_y, 1)],
        "facing": round(w.world.worm.facing_dir, 3),
        "midline": _compact_midline(w.world.worm.midline()),
        "food": [
            {"x": round(f.x, 1), "y": round(f.y, 1), "word": f.word}
            for f in w.world.food
        ],
        "word_count": w.word_count,
        "recent_words": w.recent_words[-3:],
        "paused": w.world.paused,
        # Lifelike condition for the specimen-tray labels; keys appear only
        # when the features are on (same policy as snapshot()/api/worms).
        **({"satiety": round(w.world.satiety, 3), "dead": w.world.dead}
           if getattr(w.world, "_hunger_on", False) else {}),
    }


def _corpus_title(flask_name: str) -> str | None:
    """Short display title for a non-hamlet flask corpus, else None."""
    # Label every flask when WORMLET_FLASK_TEXTS is configured — including
    # hamlet, so a mixed tray reads evenly. Unset (stock) → no labels,
    # payload unchanged.
    c = corpus_for_flask_name(flask_name)
    if not c:
        return None
    from corpus import library
    return library.DISPLAY_TITLES.get(c, c)


def _overview_payload() -> dict:
    """When generations are enabled, broadcast the per-flask structure so
    the frontend can render 4 sections side by side. In legacy mode, wrap
    the single worm list as a single 'default' flask so the frontend
    contract stays the same."""
    tick = WORMS[0].world.tick_count if WORMS else 0
    if FLASKS:
        return {
            "type": "overview",
            "tick": tick,
            "flasks": [
                {
                    "name": f.name,
                    "display": f.display,
                    # Corpus label for the flask header ("Flask 2 · Tao Teh
                    # King..."); absent key = hamlet, so pre-multi-corpus
                    # clients and payloads are unchanged.
                    **({"corpus": _corpus_title(f.name)}
                       if _corpus_title(f.name) else {}),
                    "generation": f.state.generation if f.state else 0,
                    "worms": [_worm_overview_dict(w, f.name) for w in f.worms],
                }
                for f in FLASKS
            ],
        }
    return {
        "type": "overview",
        "tick": tick,
        "flasks": [{
            "name": "default",
            "display": "Worms",
            "generation": 0,
            "worms": [_worm_overview_dict(w, "default") for w in WORMS],
        }],
    }


def _build_snapshot(worm: Worm) -> dict:
    """Same shape as v5's World.snapshot(), kept inline so we don't add
    snapshot() back to the sim package."""
    w = worm.world
    midline = w.worm.midline()
    VIS_THRESHOLD = 1.0
    raw = w.brain.activity()
    neurons_active = {n: round(v, 1) for n, v in raw.items() if v > VIS_THRESHOLD}
    return {
        "world": {"w": 1600.0, "h": 1000.0},
        "body_kind": w.body_kind,
        "midline": [[round(x, 2), round(y, 2)] for x, y in midline],
        "head": [round(w.worm.target_x, 2), round(w.worm.target_y, 2)],
        "facing": round(w.worm.facing_dir, 4),
        "speed": round(w.worm.speed, 4),
        "food": [
            {"x": round(f.x, 2), "y": round(f.y, 2), "word": f.word,
             "line_id": f.line_id, "word_idx": f.word_idx, "edible": f.edible}
            for f in w.food
        ],
        "smells": [
            {"word": s["word"],
             # See sim/world.py: the viewer joins smells to food by identity,
             # not position — the two are sampled at different tick rates.
             "line_id": s["line_id"], "word_idx": s["word_idx"],
             "x": round(s["x"], 2), "y": round(s["y"], 2),
             "distance": round(s["distance"], 2),
             "pca": [round(x, 4) for x in s["pca"]],
             "neurons": s["neurons"],
             "direction_factor": round(s["direction_factor"], 3),
             "distance_factor": round(s["distance_factor"], 3)}
            for s in w.sensed_smells.values()
        ],
        "residual": {
            "pca": [round(x, 4) for x in getattr(w, "_last_residual_pca", [0.0] * 12)],
            "words": [{"word": wd, "decay": dc}
                      for wd, dc in getattr(w, "_last_residual_words", [])],
        },
        "motor": {"L": round(w.brain.accum_left, 2),
                  "R": round(w.brain.accum_right, 2)},
        "stim": {"hunger": w.stim_hunger, "nose_touch": w.stim_nose_touch,
                 "food_sense": w.stim_food_sense},
        "paused": w.paused,
        "neurons": neurons_active,
        # The worm's chemosensory memory — the specimen card's "recently
        # ingested" reads this (it was missing from this inline snapshot,
        # which predates the card; World.snapshot() always had it).
        "recent_eaten": list(w._recent_eaten),
        # Lifelike keys only when the features are on (site-wide policy;
        # the per-feature gating lives in World.lifelike_payload).
        **w.lifelike_payload(),
    }


def _focus_payload(worm: Worm, flask_name: str = "default") -> dict:
    snap = _build_snapshot(worm)
    snap["type"] = "state"
    snap["name"] = worm.name
    snap["flask"] = flask_name
    snap["word_count"] = worm.word_count
    return snap


_BROADCAST_SEND_TIMEOUT = 1.0  # seconds; per-client cap so one slow consumer can't stall sim_loop


async def _broadcast(clients: set[WebSocket], payload: dict) -> None:
    if not clients:
        return
    msg = json.dumps(payload)

    async def _send(ws: WebSocket):
        try:
            await asyncio.wait_for(ws.send_text(msg), timeout=_BROADCAST_SEND_TIMEOUT)
            return None
        except Exception:
            return ws

    snapshot = list(clients)
    results = await asyncio.gather(*(_send(ws) for ws in snapshot), return_exceptions=True)
    for r in results:
        if isinstance(r, WebSocket):
            clients.discard(r)


def _atomic_write_json(path, payload) -> None:
    """Write JSON to `path` via temp-file + rename so a mid-write crash
    leaves either the OLD or the NEW content on disk, never a partial.
    POSIX rename is atomic on the same filesystem."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def _mutate_seed(s: int) -> int:
    """Numerical Recipes LCG step — deterministic, well-mixed, keeps the
    result a positive 31-bit int. Each generation gets a fresh seed
    while staying fully reproducible from (base_seed, gen_count)."""
    return (s * 1664525 + 1013904223) & 0x7FFFFFFF


# Common random numbers (2026-09-01). The seed's ENTIRE influence on a life is
# `Connectome.rand_excite()` — one draw of 40 random neurons kicked at birth —
# plus the body's initial pose. The text scroller takes no rng at all, so every
# worm in a flask already reads an identical word stream. Giving each worm its
# OWN seed therefore did nothing except hand each genome a different random kick
# into a chaotic 300-neuron network, and that draw was confounded with the
# genome in every fitness comparison the NES made.
#
# Measured on data-trio-4 gens 1-153 (3 flasks, 459 generation-observations)
# BEFORE this change: a top-5 genome carried over VERBATIM as an elite beat a
# brand-new random mutant by Cohen's d = -0.009, 95% CI [-0.080, +0.061]. Zero,
# bounded tight. Consecutive-generation rank correlation ~0; the top-ranked worm
# changed in ~90% of generations though 5 of 7 genomes were unchanged. The same
# null holds for tokens eaten (d = +0.068), a purely behavioural measure the
# judge never touches — so this was never only judge noise.
#
# One shared seed per flask per generation is the standard ES fix (common random
# numbers): every worm in a generation faces the identical world AND the
# identical birth kick, so a within-generation fitness difference is
# attributable to the genome alone. The seed still changes every generation, so
# nothing overfits to one draw. Elites do NOT become twins — the N_ELITES
# carried genomes are N DIFFERENT worms' genomes, never copies of one.
# WORMLET_COMMON_SEED=0 restores the old per-worm chains exactly (A/B).
COMMON_SEED = os.environ.get("WORMLET_COMMON_SEED", "1") not in ("0", "false", "")


def _respawn_flask(flask: WormGroup, new_weights: dict) -> None:
    """Install new per-worm weights + step the seed for the next generation,
    and reset poem state. Caller has already persisted the previous gen's
    artifacts (including pre-step seed.txt) to disk, and has already stepped +
    rebuilt the flask's shared embedding model (v7.1), so the new Worlds pick up
    the flask's next-generation embedder by reference."""
    # Under COMMON_SEED the whole flask advances ONE chain, anchored to the
    # first worm's current seed so a running lineage keeps its reproducibility
    # from (base_seed, gen_count) instead of restarting the sequence.
    shared_seed = (_mutate_seed(flask.worms[0].seed)
                   if COMMON_SEED and flask.worms else None)
    for w in flask.worms:
        wt = new_weights.get(w.name)
        if wt is None:
            continue
        # Step the seed for the new generation. Persist atomically so a crash
        # mid-respawn leaves either the OLD or NEW seed on disk, never a
        # partial. The per-generation snapshot in
        # data/generations/<flask>/gen-NNNN/<worm>/seed.txt records which
        # seed was used FOR THAT generation (it was already written by
        # run_generation_rollover BEFORE this respawn, capturing w.seed at
        # the moment the previous generation ran).
        w.seed = shared_seed if shared_seed is not None else _mutate_seed(w.seed)
        tmp = w.poem_path.parent / "seed.txt.tmp"
        tmp.write_text(str(w.seed))
        tmp.replace(w.poem_path.parent / "seed.txt")
        _atomic_write_json(w.poem_path.parent / "weights.json", wt)
        try:
            w.poem_file.close()
        except Exception:
            pass
        # state.generation was already incremented by the rollover, so it is
        # the generation this new world will live — and therefore which
        # window of a long corpus it reads (corpus.library.EPOCH_LINES).
        w.world = World(seed=w.seed, weights=wt, embedding_model=flask.embedding_model,
                        corpus=corpus_for_flask_name(flask.name),
                        corpus_epoch=(flask.state.generation if flask.state else 0))
        w.poem_path.write_text("")  # truncate previous-generation poem
        w.poem_file = open(w.poem_path, "a", buffering=1)
        w.word_count = 0
        w.recent_words = []
        # The previous generation's mid-gen checkpoint is now meaningless (and
        # its generation number is stale); drop it so the new generation can't
        # accidentally resume from it.
        _delete_checkpoint(w)
    # v7.1: the Worlds (and their IK chains) were just rebuilt, so re-adopt them
    # into a fresh batched body for the new generation.
    flask.body = build_flask_body(flask.worms)
    flask.corpus_exhausted_at = None


def _generation_keepalive() -> None:
    """Bump _LAST_TICK_AT so the tick watchdog doesn't fire while sim_loop
    is paused for scoring."""
    global _LAST_TICK_AT
    _LAST_TICK_AT = time.monotonic()


def _run_all_flask_rollovers_sync() -> None:
    """Synchronously roll over every flask, then call the meta-gardener,
    then commit + purge everything atomically. Runs in a worker thread
    so the event loop stays responsive for the progress overlay.

    Atomicity matters: we want either ALL six flasks' data + the meta
    log in git for an epoch, or none. So per-flask rollovers no longer
    commit themselves (they pass run_gardener=False which now also
    skips commit+purge); a single git commit at the end covers
    everything."""
    from server.gardener import maybe_write_meta_log
    from server.generations import GENERATIONS_ROOT, _purge_gen_dir

    # Initialize the cumulative progress totals BEFORE the per-flask loop
    # so run_generation_rollover doesn't reset them per-flask (it skips
    # the reset when worms_total is already > 0). This gives the overlay
    # one smooth 0→N bar instead of one that jumps back to 0 each flask.
    GENERATION_PROGRESS.worms_total = sum(len(f.worms) for f in FLASKS)
    GENERATION_PROGRESS.worms_done = 0
    GENERATION_PROGRESS.started_at = time.time()

    new_weights_by_flask: dict[str, dict] = {}
    per_flask_scoring: dict[str, dict] = {}

    for flask in FLASKS:
        LOG.info("rollover starting for %s gen=%d",
                 flask.name, (flask.state.generation if flask.state else 0) + 1)
        try:
            # run_generation_rollover handles judging + NES + per-worm
            # artifact writing + (optionally) git commit for this flask.
            new_weights = run_generation_rollover(
                flask.worms, flask.state, GENERATION_PROGRESS, _generation_keepalive,
                run_gardener=False,  # meta-gardener fires once after all flasks
            )
            new_weights_by_flask[flask.name] = new_weights
            per_flask_scoring[flask.name] = {
                "best_score": (flask.state.best_score_history[-1]
                               if flask.state.best_score_history else 0.0),
                "generation": flask.state.generation,
            }
        except Exception:
            LOG.exception("flask %s rollover raised; continuing", flask.name)

    # Nothing rolled over (e.g. the judge is down and every flask hit the
    # all-zero guard): there is no new epoch, so there is nothing to record.
    # Before 2026-12-06 this fell through and re-wrote the PREVIOUS epoch's
    # winner.json with a fresh timestamp, re-published it and git-committed it
    # — once per retry, every ~12 s per process. When the Anthropic credit ran
    # out (2026-11-10) that produced ~98k identical "epoch 0192" commits on
    # origin/main and ~196k more locally before a stale index.lock happened to
    # stop it. Also skips the embedder step, which would otherwise hill-climb
    # on the stale fitness of a generation it already stepped on.
    if not new_weights_by_flask:
        LOG.warning("no flask rolled over; skipping gardener/winner/publish/"
                    "commit/purge until the next corpus exhaustion retries")
        return

    # Meta-gardener observes all flasks at once and writes one log per
    # epoch (after all six flasks have rolled over).
    try:
        epoch_num = max((f.state.generation if f.state else 0) for f in FLASKS) if FLASKS else 0
        log_path = maybe_write_meta_log(
            flasks=FLASKS,
            generation_num=epoch_num,
            keepalive=_generation_keepalive,
        )
        if log_path:
            LOG.info("meta-gardener wrote %s", log_path)
        else:
            LOG.info("meta-gardener PASSed or was skipped")
    except Exception:
        LOG.exception("meta-gardener raised; continuing without log")

    # --- Find the GLOBAL winner across all 36 worms for this epoch ---
    # Each per-flask metadata.json already has the flask's best_score +
    # ranked worms. Cross-flask comparison picks the single (flask, worm)
    # pair with the highest fitness — that's the only worm whose full
    # weights+poem we keep locally after purge.
    global_winner_flask: str | None = None
    global_winner_worm: str | None = None
    global_winner_score = float("-inf")
    for flask in FLASKS:
        gen = flask.state.generation if flask.state else 0
        if gen < 1:
            continue
        gen_dir = GENERATIONS_ROOT / flask.name / f"gen-{gen:04d}"
        try:
            md = json.loads((gen_dir / "metadata.json").read_text())
            score = md.get("best_score", float("-inf"))
            if score > global_winner_score and md.get("ranks"):
                global_winner_score = score
                global_winner_flask = flask.name
                global_winner_worm = md["ranks"][0]
        except Exception:
            LOG.exception("couldn't read metadata for %s gen-%04d", flask.name, gen)

    # Record the global winner alongside the meta-gardener log so the epoch's
    # winner is part of the archival record. The file is small and shows
    # provenance: which flask, which worm, which epoch, what they scored.
    if global_winner_flask and epoch_num >= 1:
        meta_dir = GENERATIONS_ROOT / "meta" / f"gen-{epoch_num:04d}"
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / "winner.json").write_text(json.dumps({
            "epoch": epoch_num,
            "flask": global_winner_flask,
            "worm": global_winner_worm,
            "fitness": global_winner_score,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }))
        LOG.info("epoch %d global winner: %s/%s (fitness=%.3f)",
                 epoch_num, global_winner_flask, global_winner_worm, global_winner_score)

    # --- Publish the winning worm to the board tree (replaces the git path) ---
    # No more per-generation git commits: multiple servers racing to push to one
    # shared branch failed non-fast-forward and bloated history with ~19M lines
    # of JSON. Instead each process publishes its winner into its OWN subtree
    # under board_publish/, served at /board over the tunnel — see
    # server/board_publish.py. Disjoint writers => no race, no lock, no rebase.
    GENERATION_PROGRESS.phase = gens_mod.PHASE_COMMITTING
    _generation_keepalive()
    published = False
    if (os.environ.get("WORMLET_BOARD_PUBLISH", "1") != "0"
            and global_winner_flask and epoch_num >= 1):
        try:
            from server.board_publish import publish_board_bundle, PROCESS_ID
            published = publish_board_bundle(
                process_id=PROCESS_ID,
                generations_root=GENERATIONS_ROOT,
                epoch=epoch_num,
                winner_flask=global_winner_flask,
                winner_worm=global_winner_worm,
                winner_score=global_winner_score,
                keepalive=_generation_keepalive,
            )
        except Exception:
            LOG.exception("epoch %d board publish raised; data still on disk", epoch_num)
        if published:
            LOG.info("epoch %d published board bundle for %s", epoch_num, PROCESS_ID)
        else:
            LOG.warning("epoch %d board publish failed; data still on disk", epoch_num)
    else:
        LOG.info("epoch %d board publish skipped (disabled or no winner)", epoch_num)

    # --- Optional: archive every worm's brain in git (WORMLET_GIT_COMMIT=1) ---
    # Re-enabled 2026-10-11 now that ONE host runs all poetry processes: the
    # four processes serialize on _repo_commit_lock, so the cross-server race
    # that bloated history in July cannot recur. One commit per epoch carries
    # every flask's generations/ tree + the meta log; the purge below then
    # trims local disk, since git holds the full record again. Needs
    # v7/.gitignore to let data/poetry-*/generations/ through.
    committed = False
    if os.environ.get("WORMLET_GIT_COMMIT", "0") == "1" and epoch_num >= 1:
        from server.generations import _git_commit
        paths = [GENERATIONS_ROOT / f.name for f in FLASKS] + [GENERATIONS_ROOT / "meta"]
        paths = [q for q in paths if q.exists()]
        msg = (f"epoch {epoch_num:04d} [{GENERATIONS_ROOT.parent.name}]: "
               f"winner={global_winner_flask}/{global_winner_worm} ({global_winner_score:.3f})")
        try:
            committed = _git_commit(msg, paths, keepalive=_generation_keepalive)
        except Exception:
            LOG.exception("epoch %d git commit raised; data still on disk", epoch_num)
        LOG.info("epoch %d git commit %s", epoch_num, "pushed" if committed else "skipped/failed")

    # --- Purge bulky files only after the winner is safely published ---
    # Global-winner policy: only the (global_winner_flask, global_winner_worm)
    # pair gets its weights.json + poem_clean.txt kept. Every other worm in
    # every flask is fully purged (still keeping fitness/seed/scores for the
    # gardener to read). NOTE: purged files are no longer recoverable from git —
    # the published winner bundle is now the durable record, so only the winner's
    # weights survive. Non-winner weights become ephemeral (as before, they were
    # only ever kept in git history).
    purge_anyway = os.environ.get("WORMLET_PURGE_ANYWAY", "0") == "1"
    if published or committed or purge_anyway:
        for flask in FLASKS:
            gen = flask.state.generation if flask.state else 0
            if gen < 1:
                continue
            gen_dir = GENERATIONS_ROOT / flask.name / f"gen-{gen:04d}"
            kept_worm = (global_winner_worm
                         if flask.name == global_winner_flask else None)
            try:
                _purge_gen_dir(gen_dir, kept_worm=kept_worm)
            except Exception:
                LOG.exception("purge for %s gen-%04d raised; continuing", flask.name, gen)

    # --- v7.1: step each flask's INDEPENDENT embedder (no barrier) ---
    # Every flask hill-climbs its own embedder from its worms' mean fitness and
    # rebuilds its shared model in place, so _respawn_flask below installs the
    # next candidate. Wrapped per-flask so one embedder hiccup can't block the
    # brain respawn — and, crucially, no flask waits on any other.
    for flask in FLASKS:
        try:
            _step_flask_embedder(flask)
        except Exception:
            LOG.exception("flask %s embedder step raised; continuing", flask.name)

    # Install new weights into each flask only after all rollovers + the
    # meta-gardener + commit + purge have completed. Doing this in a separate
    # pass keeps each flask's poem.txt and gen-NNNN files intact until the
    # gardener has read them.
    GENERATION_PROGRESS.phase = gens_mod.PHASE_RESPAWNING
    for flask in FLASKS:
        new_weights = new_weights_by_flask.get(flask.name)
        if new_weights:
            _respawn_flask(flask, new_weights)


def _embedder_path(flask_name: str) -> Path:
    from server.generations import GENERATIONS_ROOT
    return GENERATIONS_ROOT / flask_name / "embedder.json"


def _step_flask_embedder(flask: WormGroup) -> None:
    """Advance ONE flask's independent embedder by a (1+1)-ES generation, using
    the mean fitness of its worms as the deployed candidate's score, then rebuild
    the flask's shared EmbeddingModel in place so the subsequent respawn installs
    the next candidate. Self-contained per flask — no barrier, no other flask
    involved, so a fast flask never blocks on a slow one."""
    # 2026-08-13: no-op under the default UMAP encoder — the chemosensory
    # encoder is frozen, so there is no genome to step. Guarded here rather
    # than in the callers so both rollover paths get it, and so a run switched
    # back to WORMLET_ENCODER=learned resumes its ES with no other change.
    if embedding.encoder_mode() != embedding.ENCODER_LEARNED:
        return
    est = flask.embedder_state
    model = flask.embedding_model
    if est is None or model is None or not flask.worms:
        return
    scores = [float(w.last_fitness) for w in flask.worms]
    mean_fit = sum(scores) / len(scores)
    flask_emb.step(est, mean_fit)
    est.save(_embedder_path(flask.name))
    model.set_genome(est.candidate_vec())   # rebuilds the shared E-table
    LOG.info("flask %s embedder gen=%d σ=%.4f incumbent=%s mean=%.4f",
             flask.name, est.generation, est.sigma,
             f"{est.incumbent_score:.4f}" if est.incumbent_score is not None else "—",
             mean_fit)


def _run_experiment_rollover_sync() -> None:
    """Experiment-mode rollover: roll over every flask (POS scoring, no LLM,
    no commit). Each flask evolves independently and writes its own light
    artifacts + (every gardener_every gens) its own gardener log into its own
    data dir. Simpler than the prod path — no meta-gardener, no global-winner
    dance."""
    if not FLASKS or EXPERIMENT is None:
        return
    # Pre-seed cumulative progress totals so run_experiment_rollover doesn't
    # reset the bar per-flask (it skips the reset when worms_total > 0), giving
    # the overlay one smooth 0→N bar across all flasks instead of a per-flask
    # reset — same approach as the prod path.
    GENERATION_PROGRESS.worms_total = sum(len(f.worms) for f in FLASKS)
    GENERATION_PROGRESS.worms_done = 0
    GENERATION_PROGRESS.started_at = time.time()
    for flask in FLASKS:
        try:
            new_weights = run_experiment_rollover(
                flask.worms, flask.state, GENERATION_PROGRESS, EXPERIMENT,
                keepalive=_generation_keepalive,
            )
            GENERATION_PROGRESS.phase = gens_mod.PHASE_RESPAWNING
            _step_flask_embedder(flask)   # v7.1: this flask's own embedder ES
            _respawn_flask(flask, new_weights)
        except Exception:
            LOG.exception("experiment rollover raised for %s; continuing", flask.name)


async def _trigger_generation_rollover() -> None:
    """Drive one end-of-generation cycle across all flasks. Runs the
    synchronous heavy lifting in a thread so the event loop stays
    responsive for /healthz and the progress overlay."""
    LOG.info("starting epoch rollover (%d flasks)", len(FLASKS))
    # Tell the external healthcheck watchdog we're deliberately busy: even
    # though the rollover runs in a thread, the live API judge calls + NES
    # math can saturate the GIL enough to make HTTP probes slow. The
    # watchdog skips its check entirely while this lock exists, so it can't
    # SIGKILL us mid-rollover (which would corrupt the generation it's scoring).
    _set_rollover_lock(True)
    try:
        if EXPERIMENT is not None:
            await asyncio.to_thread(_run_experiment_rollover_sync)
        else:
            await asyncio.to_thread(_run_all_flask_rollovers_sync)
        LOG.info("epoch rollover complete")
    except Exception as e:
        LOG.exception("epoch rollover failed")
        GENERATION_PROGRESS.error = str(e)
    finally:
        GENERATION_PROGRESS.phase = PHASE_RUNNING
        _set_rollover_lock(False)
        _generation_keepalive()


def _iter_flask_worms():
    """Yield (flask_name, worm) for every worm in every flask. In legacy
    single-group mode, FLASKS is empty and we yield ('default', w) for
    every worm in WORMS instead."""
    if FLASKS:
        for f in FLASKS:
            for w in f.worms:
                yield f.name, w
    else:
        for w in WORMS:
            yield "default", w


async def sim_loop():
    """Tick all worms at 60 Hz; broadcast overview at 10 Hz, focus at 60 Hz."""
    global _LAST_TICK_AT
    next_t = time.monotonic()
    overview_counter = 0
    epoch_exhausted_at: float | None = None
    last_checkpoint_at = time.monotonic()
    while True:
        # If a rollover is in progress, skip ticking entirely — the rollover
        # path keeps the watchdog alive via _generation_keepalive.
        if GENERATION_PROGRESS.phase not in (PHASE_RUNNING, PHASE_CORPUS_DRAINING):
            await asyncio.sleep(0.25)
            continue

        try:
            for flask_name, worm in _iter_flask_worms():
                try:
                    worm.world.tick()
                    # First tick we observe a death (or a restored-dead worm
                    # whose record was never written), log the post-mortem.
                    # Old checkpoints may restore dead=True with no record —
                    # nothing to log there, hence the record check.
                    if (worm.world.dead and worm.world.death_record is not None
                            and not worm.world.death_record.get("logged")):
                        _log_death(flask_name, worm)
                    for word in drain_and_persist(worm):
                        await _broadcast(POEM_CLIENTS, {
                            "type": "eaten",
                            "flask": flask_name,
                            "worm": worm.name,
                            "word": word,
                            "word_count": worm.word_count,
                        })
                except Exception:
                    LOG.exception("worm %s/%s tick failed; continuing", flask_name, worm.name)

            # v7.1: batched IK relaxation — one numpy pass per flask, after all
            # its worms have snapped their heads this tick. Cosmetic-only (the
            # dynamics use the head point, not the chain), so this cannot change
            # the eaten sequence; it just builds the viewer midlines fast.
            for flask in FLASKS:
                if flask.body is not None:
                    flask.body.relax()

            _LAST_TICK_AT = time.monotonic()

            # Focus broadcasts every tick for any (flask, worm) with subscribers.
            for key, clients in list(FOCUS_CLIENTS.items()):
                if not clients:
                    continue
                # key shape: "flask_name/worm_name"
                if "/" in key:
                    flask_name, worm_name = key.split("/", 1)
                else:
                    flask_name, worm_name = "default", key
                w = _find_worm(flask_name, worm_name)
                if w is None:
                    continue
                await _broadcast(clients, _focus_payload(w, flask_name))

            overview_counter += 1
            if overview_counter >= OVERVIEW_EVERY:
                overview_counter = 0
                if OVERVIEW_CLIENTS:
                    await _broadcast(OVERVIEW_CLIENTS, _overview_payload())

            # End-of-epoch detection. An "epoch" is one full corpus pass
            # across all flasks. Sim_loop waits until every flask reports
            # corpus_exhausted, then enforces a brief grace period, then
            # hands off to the joint rollover.
            if GENERATIONS_ENABLED and FLASKS:
                all_exhausted = all(f.corpus_exhausted for f in FLASKS)
                if all_exhausted:
                    if epoch_exhausted_at is None:
                        epoch_exhausted_at = time.monotonic()
                        GENERATION_PROGRESS.phase = PHASE_CORPUS_DRAINING
                        LOG.info("epoch corpus exhausted; %.1fs grace before rollover",
                                 GENERATION_GRACE_S)
                    elif time.monotonic() - epoch_exhausted_at >= GENERATION_GRACE_S:
                        epoch_exhausted_at = None
                        await _trigger_generation_rollover()
                else:
                    epoch_exhausted_at = None
                    if GENERATION_PROGRESS.phase == PHASE_CORPUS_DRAINING:
                        GENERATION_PROGRESS.phase = PHASE_RUNNING

                # Periodic mid-generation checkpoint: snapshot each worm's
                # corpus position so a restart resumes mid-sentence instead of
                # restarting the generation. Tiny JSON per worm, ~once a minute.
                if time.monotonic() - last_checkpoint_at >= CHECKPOINT_INTERVAL_S:
                    last_checkpoint_at = time.monotonic()
                    for flask in FLASKS:
                        gen = flask.state.generation if flask.state else 0
                        for w in flask.worms:
                            _write_checkpoint(w, gen)
        except Exception:
            LOG.exception("sim_loop iteration raised; watchdog will recover if persistent")

        next_t += TICK_DT
        sleep_for = next_t - time.monotonic()
        if sleep_for > 0:
            await asyncio.sleep(sleep_for)
        else:
            # Behind schedule: a single pass over all worms took longer than
            # TICK_DT (e.g. 40 worms on a 4-core box). Reset the clock, but
            # still yield to the event loop so HTTP/WebSocket handlers get a
            # slot — otherwise this loop holds the GIL indefinitely and the
            # viewer/healthz starve while the sim runs full-tilt.
            next_t = time.monotonic()
            await asyncio.sleep(0)


def _start_tick_watchdog(stall_seconds: float = 20.0, poll_seconds: float = 2.0) -> None:
    # Background thread: if WORMS[0].world.tick_count doesn't advance for stall_seconds,
    # exit so systemd's Restart=on-failure brings us back. Thread-based (not asyncio) so
    # it still fires if the event loop itself deadlocks.
    def loop() -> None:
        last_tick = -1
        last_change = time.monotonic()
        while True:
            time.sleep(poll_seconds)
            if not WORMS:
                last_change = time.monotonic()
                continue
            # Don't kill the process during a deliberate rollover freeze.
            # Reset the timer instead so we re-arm when ticking resumes.
            if GENERATION_PROGRESS.phase not in (PHASE_RUNNING, PHASE_CORPUS_DRAINING):
                last_change = time.monotonic()
                continue
            try:
                t = WORMS[0].world.tick_count
            except Exception:
                continue
            now = time.monotonic()
            if t != last_tick:
                last_tick = t
                last_change = now
                continue
            if now - last_change > stall_seconds:
                LOG.critical(
                    "watchdog: tick frozen at %d for %.1fs; exiting for systemd restart",
                    t, now - last_change,
                )
                for h in LOG.handlers:
                    try:
                        h.flush()
                    except Exception:
                        pass
                os._exit(1)

    threading.Thread(target=loop, daemon=True, name="wormlet-watchdog").start()


def _asyncio_exception_handler(loop, context: dict) -> None:
    exc = context.get("exception")
    msg = context.get("message", "unhandled asyncio exception")
    if exc is not None:
        LOG.error("asyncio: %s", msg, exc_info=(type(exc), exc, exc.__traceback__))
    else:
        LOG.error("asyncio: %s | context=%r", msg, context)


def _load_initial_default_weights() -> dict:
    """The starter connectome every flask's parent vector is seeded from.
    In lifelike mode the _lifelike gene block is injected here so a COLD-START
    lineage's parent_keys include the learning-rule genes — this must stay in
    lockstep with the fresh-file injection in orchestrator._ensure_flask_worm_dir
    or gen-1 flattening dimensions mismatch and the rollover livelocks."""
    from server.orchestrator import DEFAULT_WEIGHTS
    from sim import lifelike
    weights = json.loads(DEFAULT_WEIGHTS.read_text())
    if lifelike.any_enabled():
        lifelike.ensure_params(weights)
    return weights


@asynccontextmanager
async def lifespan(app: FastAPI):
    global FLASKS, WORMS, WORM_BY_KEY, _STARTED_AT, _LAST_TICK_AT
    _STARTED_AT = time.monotonic()
    _LAST_TICK_AT = time.monotonic()

    if GENERATIONS_ENABLED:
        # Build the flasks first (load_flasks reads each worm's existing
        # poem.txt to recover word_count). Then, per worm, either resume from
        # a same-generation checkpoint (keep the partial poem, restore the
        # scroll position) or reset to a clean generation. This replaces the
        # old blanket truncate-everything-at-startup behavior.
        per_flask_worms = load_flasks(n_flasks=N_FLASKS, n_worms_per_flask=N_WORMS_PER_FLASK)
        default_weights = _load_initial_default_weights()
        FLASKS = []
        for fi, worms in enumerate(per_flask_worms):
            # Experiment mode: name flasks after the experiment mode (e.g.,
            # "words"), so the generation artifacts land at
            # data/generations/words/gen-NNNN/ inside this process's isolated
            # data dir. With a single flask we keep the bare mode name (back-
            # compat with existing single-flask experiment data); with N>1 we
            # suffix so the flasks don't collide on the same data dir.
            if EXPERIMENT is not None:
                if N_FLASKS == 1:
                    flask_name = EXPERIMENT.mode
                    flask_display = EXPERIMENT.label
                else:
                    flask_name = f"{EXPERIMENT.mode}_{fi + 1}"
                    flask_display = f"{EXPERIMENT.label} {fi + 1}"
            else:
                flask_name = f"flask_{fi + 1}"
                flask_display = f"Flask {fi + 1}"
            state = GenerationState.load_or_init(flask_name, default_weights)
            # v7.1: this flask's OWN embedder lineage + single shared model.
            # Each flask gets a distinct seed (base + index) so the embedders
            # diverge; the model is shared by every worm in the flask so the
            # precomputed E-table is built once per generation, not per worm.
            emb_seed = EMBEDDING_SEED + fi
            emb_state = flask_emb.FlaskEmbedderState.load_or_init(
                _embedder_path(flask_name), flask_name, seed=emb_seed)
            emb_model = flask_emb.build_model(
                emb_state, corpus=corpus_for_flask_name(flask_name) or "hamlet")
            attach_flask_model(worms, emb_model)
            FLASKS.append(WormGroup(
                name=flask_name,
                display=flask_display,
                worms=worms,
                state=state,
                embedder_state=emb_state,
                embedding_model=emb_model,
                body=build_flask_body(worms),   # v7.1: batched IK body
            ))
            WORMS.extend(worms)
            for w in worms:
                WORM_BY_KEY[(flask_name, w.name)] = w
        # After every flask exists: the resume decision is process-wide, not
        # per flask (joint rollover barrier — see _restore_or_reset_all).
        _restore_or_reset_all(FLASKS)
        if EXPERIMENT is not None:
            LOG.info("experiment mode %r: loaded %d flask(s) × %d worms",
                     EXPERIMENT.mode, len(FLASKS),
                     len(FLASKS[0].worms) if FLASKS else 0)
        else:
            LOG.info("loaded %d flasks × %d worms = %d total",
                     len(FLASKS), len(FLASKS[0].worms) if FLASKS else 0, len(WORMS))
    else:
        # Legacy single-group mode for backward compat.
        # Guard against a silent misconfig: if generation data already exists
        # on disk (flask_*/ dirs) but generations are disabled — almost always
        # a stripped/truncated /home/web/.wormlet.env — we'd quietly fall back
        # here and the evolution loop would never run while the server still
        # answers 200. That hid a 3.5-day stall once. Boot anyway (so the
        # viewer stays up), but scream in the log so it's caught in seconds.
        from server.generations import GENERATIONS_ROOT
        existing_flasks = sorted(GENERATIONS_ROOT.glob("flask_*")) if GENERATIONS_ROOT.exists() else []
        if existing_flasks:
            LOG.error(
                "MISCONFIG: generation data exists (%s) but GENERATIONS_ENABLED is off "
                "— booting in legacy single-group mode; the evolution loop will NOT run. "
                "Check WORMLET_GENERATIONS_ENABLED / WORMLET_N_FLASKS in /home/web/.wormlet.env "
                "(known-good copy: .wormlet.env.bak).",
                ", ".join(p.name for p in existing_flasks),
            )
        n = int(os.environ.get("WORMLET_N_WORMS", "0")) or None
        WORMS = load_worms(n_worms=n)
        for w in WORMS:
            WORM_BY_KEY[("default", w.name)] = w
        LOG.info("loaded %d worms (legacy single-group mode): %s",
                 len(WORMS), [w.name for w in WORMS])

    _ensure_debug_secret()
    asyncio.get_running_loop().set_exception_handler(_asyncio_exception_handler)
    _start_tick_watchdog()
    task = asyncio.create_task(sim_loop())
    try:
        yield
    finally:
        task.cancel()
        for w in WORMS:
            w.close()


app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def disable_cdn_cache(request, call_next):
    """Tell Cloudflare and the browser not to cache our HTML/JS/CSS. This
    is a dev project iterating quickly; we'd rather pay the origin hit
    than serve stale code. `CDN-Cache-Control` is the directive Cloudflare
    respects independently of the browser's `Cache-Control`."""
    response = await call_next(request)
    path = request.url.path
    if (path.startswith("/static/") or path.startswith("/focus/")
            or path in ("/", "/poems", "/about")
            # Board manifests must always be fresh so boards see new generations;
            # the gen-NNNN/* payloads they point at are immutable and may cache.
            or path.endswith("/latest.json") or path.endswith("/index.json")):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["CDN-Cache-Control"] = "no-store"
    return response


# --- HTML pages ---

@app.get("/")
async def index(request: Request):
    return ui_variant.page(request, "index.html")


@app.get("/focus/{name}")
async def focus_page(request: Request, name: str):
    return ui_variant.page(request, "focus.html")


@app.get("/focus/{flask}/{name}")
async def focus_page_flask(request: Request, flask: str, name: str):
    return ui_variant.page(request, "focus.html")


@app.get("/poems")
async def poems_page(request: Request):
    return ui_variant.page(request, "poems.html")


@app.get("/about")
async def about_page(request: Request):
    return ui_variant.page(request, "about.html")


@app.get("/graveyard")
async def graveyard_page():
    return FileResponse(VIEWER_DIR / "graveyard.html")


@app.get("/favicon.ico")
async def favicon():
    """Browsers (and feed readers, and link unfurlers) request /favicon.ico
    at the site root whatever the pages declare. Serve the one SVG mark —
    modern browsers honour the content type over the extension; the rest get
    the <link> that viewer/palette.js injects into every page."""
    return FileResponse(VIEWER_DIR / "favicon.svg", media_type="image/svg+xml")


# (monotonic_at, rss_kb). at == 0.0 means never fetched; a None value IS
# cached, so a host where ps fails costs one fork per TTL, not one per probe.
_RSS_CACHE: tuple[float, int | None] = (0.0, None)
_RSS_TTL_S = 30.0


def _rss_kb() -> int | None:
    """Current resident set size in KB, or None if `ps` won't say.

    Shells out because FreeBSD has no /proc to read and the jail has no
    psutil. Cached for _RSS_TTL_S: /healthz is hit by the metrics cron every
    minute and by the health watchdog besides, and a fork per probe is a silly
    price for a number that moves on the scale of minutes.

    Exists because the long-run RSS climb has never actually been recorded.
    On 2026-09-07 the process sat at 1.36 GB against a measured ~190 MB
    baseline (13 MB bare, 116 MB after sim.world pulls in nltk, 124 MB with
    all 30 Worlds built), with /debug/objects reporting 30/30 live Worlds and
    ~200k gc-tracked objects — so ~1.1 GB is real but invisible to the object
    census, and only a time series can say whether it GROWS. Between-rollover
    slope means a leak; steps at rollovers that plateau mean the allocator is
    holding a high-water mark and there is no leak to fix."""
    global _RSS_CACHE
    at, val = _RSS_CACHE
    now = time.monotonic()
    if at and now - at < _RSS_TTL_S:
        return val
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                             capture_output=True, text=True, timeout=5)
        val = int(out.stdout.strip())
    except Exception:            # noqa: BLE001 — health must never 500 on this
        val = None
    _RSS_CACHE = (now, val)
    return val


@app.get("/healthz")
async def healthz():
    now = time.monotonic()
    tick = WORMS[0].world.tick_count if WORMS else 0
    # to_thread so the fork can never sit on the event loop: _start_tick_watchdog
    # exits the process after a 20s tick stall, and /healthz is exactly what
    # gets probed when the box is already struggling.
    rss_kb = await asyncio.to_thread(_rss_kb)
    return JSONResponse({
        "tick": tick,
        "uptime_s": round(now - _STARTED_AT, 1),
        "last_tick_advance_s_ago": round(now - _LAST_TICK_AT, 2),
        # Memory, for the leak hunt. rss_kb is current and can fall; peak only
        # ever rises, which is the cleaner signal for a high-water ratchet.
        # ru_maxrss is KB on FreeBSD and Linux alike (bytes on macOS — this
        # never runs there).
        "rss_kb": rss_kb,
        "rss_peak_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        # The ACTUAL encoder in use, not a hardcoded label — this was pinned to
        # the string "learned" and so reported "learned" even after the process
        # was switched to the frozen UMAP encoder, which makes it useless for
        # verifying a cutover. Reads the live model so it reflects reality.
        "embedding": embedding.get_model().mode,
        "pos_channel": "corpus_grammar",
        "generations_enabled": GENERATIONS_ENABLED,
        "flasks": [
            {"name": f.name, "display": f.display,
             "generation": (f.state.generation if f.state else 0),
             "sigma": (f.state.sigma if f.state else None),
             "n_worms": len(f.worms)}
            for f in FLASKS
        ],
        "n_worms_total": len(WORMS),
        "clients": {
            "overview": len(OVERVIEW_CLIENTS),
            "focus": {name: len(s) for name, s in FOCUS_CLIENTS.items() if s},
            "poems": len(POEM_CLIENTS),
        },
    })


@app.get("/api/experiment")
async def api_experiment():
    """Tell the frontend which experiment THIS process is, plus the full
    dropdown list so the page header can render the switcher. `current` is
    None when the legacy / prod path is active (the shared JS still
    renders the switcher; prod just appears highlighted)."""
    cur = EXPERIMENT
    if cur is None:
        # Legacy poetry process: which of the 4 poetry viewers am I? Set via
        # WORMLET_VIEW_MODE in the unit (poetry / poetry_2 / poetry_3 / poetry_4).
        view_mode = os.environ.get("WORMLET_VIEW_MODE", "poetry")
        cur = experiments.by_mode(view_mode)
    return JSONResponse({
        "current": cur.mode if cur else "poetry",
        "current_label": cur.label if cur else "Coherent poetry (prod)",
        "current_blurb": cur.blurb if cur else (
            "The real experiment — Claude Haiku judges windows for emotional + coherent impact."
        ),
        "options": experiments.all_for_dropdown(),
    })


@app.get("/api/generation_status")
async def generation_status():
    """Frontend polls this every ~500ms during rollover to drive the
    progress overlay. Returns the live GenerationProgress as JSON; phase
    is 'running' the rest of the time."""
    p = GENERATION_PROGRESS
    return JSONResponse({
        "enabled": GENERATIONS_ENABLED,
        "phase": p.phase,
        "group": p.group,
        "generation": p.generation,
        "worms_total": p.worms_total,
        "worms_done": p.worms_done,
        "started_at": p.started_at,
        "elapsed_s": round(time.time() - p.started_at, 1) if p.started_at else 0,
        "error": p.error,
    })


# --- API ---

_GRAPH_PAYLOAD: dict | None = None


def _build_graph_payload() -> dict:
    worm = WORMS[0]
    brain = worm.world.brain
    neurons = brain.neurons
    idx = {n: i for i, n in enumerate(neurons)}
    edges = [
        [idx[pre], idx[post], w]
        for pre, targets in brain.weights.items()
        for post, w in targets.items()
    ]
    positions_path = V6_ROOT / "sim" / "neuron_positions.json"
    raw_pos = json.loads(positions_path.read_text()) if positions_path.exists() else {}
    positions = [raw_pos.get(n) for n in neurons]
    muscle_prefixes = set(MUSCLE_PREFIXES)
    food_set = set(FOOD_SENSE_NEURONS)
    nose_set = set(NOSE_TOUCH_NEURONS)
    hunger_set = set(HUNGER_NEURONS)
    return {
        "neurons": neurons,
        "edges": edges,
        "positions": positions,
        "fire_threshold": 30,
        "muscle_indices": [i for i, n in enumerate(neurons) if n[:3] in muscle_prefixes],
        "sensory_indices": [i for i, n in enumerate(neurons) if n in SENSORY_NEURONS],
        "chemosensory_indices": [i for i, n in enumerate(neurons) if n in CHEMOSENSORY_NEURONS],
        "motor_indices": [i for i, n in enumerate(neurons) if n in MOTOR_NEURONS],
        "food_indices": [i for i, n in enumerate(neurons) if n in food_set],
        "nose_indices": [i for i, n in enumerate(neurons) if n in nose_set],
        "hunger_indices": [i for i, n in enumerate(neurons) if n in hunger_set],
    }


@app.get("/api/graph")
async def graph():
    global _GRAPH_PAYLOAD
    if _GRAPH_PAYLOAD is None:
        _GRAPH_PAYLOAD = _build_graph_payload()
    return JSONResponse(_GRAPH_PAYLOAD)


_CORPUS_PCA_FILE_CACHE: dict | None = None
_CORPUS_UMAP_FILE_CACHE: dict | None = None


@app.get("/api/corpus_pca")
async def corpus_pca():
    """Serves the precomputed Hamlet PCA artifact (built once by
    scripts/build_corpus_pca.py). Includes:
      - words[]            ordered list of word types
      - pca12[][]          (N, 12) — each word's chemosensory-driving vector
      - pca2[][]           (N, 2) — for the focus-page hover scatter
      - pc_neuron_pairs[]  PC index → (L_neuron, R_neuron)
      - explained_variance_ratio_12d
      - model, prefix, n_words, n_pcs
    """
    global _CORPUS_PCA_FILE_CACHE
    if _CORPUS_PCA_FILE_CACHE is None:
        from sim.chemosensory_mapping import PC_NEURON_PAIRS
        path = V6_ROOT / "cache" / "corpus_pca.json"
        if not path.exists():
            raise HTTPException(503, "corpus_pca.json missing — run scripts/build_corpus_pca.py")
        data = json.loads(path.read_text())
        data["pc_neuron_pairs"] = [list(p) for p in PC_NEURON_PAIRS]
        _CORPUS_PCA_FILE_CACHE = data
    return JSONResponse(_CORPUS_PCA_FILE_CACHE)


@app.get("/api/corpus_umap")
async def corpus_umap(flask: str | None = None):
    """Serves the precomputed Hamlet UMAP artifact (built once by
    scripts/build_corpus_umap.py). Same shape as /api/corpus_pca but with
    `umap12`/`umap12_sparse`/`umap2` instead of the `pca*` keys. The focus
    page reads `umap2` for the hover scatter; the sim still uses the PCA
    artifact for chemosensation (will swap when generational evolution
    starts)."""
    return _corpus_smell_payload(flask)


_CORPUS_SMELL_CACHE: dict[str, dict] = {}


def _corpus_smell_payload(flask: str | None) -> JSONResponse:
    """Per-corpus smell-space artifact: hamlet keeps its UMAP file; other
    corpora serve their Claude-axis caches (same shape — words/umap12/
    emotion_keys/emotions, plus "axes" naming the channels). Before this,
    every flask's focus page got Hamlet's file — radar and hover scatter
    were garbage for non-hamlet flasks."""
    corpus = (corpus_for_flask_name(flask) if flask else None) or "hamlet"
    hit = _CORPUS_SMELL_CACHE.get(corpus)
    if hit is None:
        name = ("corpus_umap.json" if corpus == "hamlet"
                else f"corpus_smell12_{corpus}.json")
        path = V6_ROOT / "cache" / name
        if not path.exists():
            raise HTTPException(503, f"{name} missing")
        hit = json.loads(path.read_text())
        _CORPUS_SMELL_CACHE[corpus] = hit
    return JSONResponse(hit)


_NEURON_BODY_CACHE: dict | None = None


@app.get("/api/neuron_body_coords")
async def neuron_body_coords():
    """Per-neuron 2D body-plan coordinates (axial in [0,1], lateral in
    [-1,+1]) for the x-ray visualization. Built once by
    scripts/build_neuron_body_coords.py from sim/neuron_positions.json."""
    global _NEURON_BODY_CACHE
    if _NEURON_BODY_CACHE is None:
        path = V6_ROOT / "cache" / "neuron_body_coords.json"
        if not path.exists():
            raise HTTPException(503, "neuron_body_coords.json missing — run scripts/build_neuron_body_coords.py")
        _NEURON_BODY_CACHE = json.loads(path.read_text())
    return JSONResponse(_NEURON_BODY_CACHE)


def _worm_entry(w) -> dict:
    """REST view of one worm. Lifelike keys (sim/lifelike.py) appear only
    when the features are on — mirrors World.snapshot(), keeps the
    default-off payload unchanged, and feeds the metrics collector."""
    entry = {"name": w.name, "seed": w.seed, "word_count": w.word_count}
    # Spin watch (task #9): always-on motion diagnostics, REST only — the
    # WS snapshot payload stays untouched.
    entry.update(w.world.motion_stats())
    entry.update(w.world.lifelike_payload())
    return entry


@app.get("/api/worms")
async def list_worms():
    """Return worms grouped by flask. In legacy mode FLASKS is empty and
    we synthesize a single 'default' flask wrapping WORMS."""
    if FLASKS:
        return JSONResponse([
            {
                "flask": f.name,
                "display": f.display,
                "worms": [_worm_entry(w) for w in f.worms],
            }
            for f in FLASKS
        ])
    return JSONResponse([{
        "flask": "default",
        "display": "Worms",
        "worms": [_worm_entry(w) for w in WORMS],
    }])


@app.get("/api/poems")
async def all_poems():
    """All poems flattened by (flask, worm). Same shape across legacy and
    flask modes; the flask key is 'default' when generations are off."""
    out: dict = {}
    for flask_name, w in _iter_flask_worms():
        if w.poem_path.exists():
            lines = w.poem_path.read_text().splitlines()
            content = [l for l in lines if l]
        else:
            content = []
        out.setdefault(flask_name, {})[w.name] = content
    return JSONResponse(out)


@app.get("/api/poems/{flask}/{name}")
async def one_poem_flask(flask: str, name: str):
    w = _find_worm(flask, name)
    if w is None:
        raise HTTPException(404, f"unknown worm {flask}/{name}")
    if w.poem_path.exists():
        return PlainTextResponse(w.poem_path.read_text())
    return PlainTextResponse("")


# --- Generations viewer (page + read-only API over data/generations/) ---
#
# Reconstructed to match the contract documented at the top of
# viewer/generations.js. All endpoints read from disk on demand; they never
# touch live sim state. Route order matters: the literal /meta/index must be
# registered before /{flask}/{gen} so it isn't captured as flask="meta".

_GV_ROOT = gens_mod.GENERATIONS_ROOT


def _gv_read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _gv_gen_nums(flask_dir: Path) -> list[int]:
    """Ascending generation numbers present under a flask (or meta) dir."""
    if not flask_dir.is_dir():
        return []
    nums = []
    for d in flask_dir.iterdir():
        if d.is_dir() and d.name.startswith("gen-"):
            try:
                nums.append(int(d.name[4:]))
            except ValueError:
                pass
    return sorted(nums)


# Separator between the owning process tag and the flask dir name in a
# qualified flask id. Must not be "/" — see _gv_flask_map.
FLASK_SEP = ":"


def _gv_is_flask_dir(d: Path) -> bool:
    if not d.is_dir() or d.name == "meta":
        return False
    try:
        return any(c.is_dir() and c.name.startswith("gen-") for c in d.iterdir())
    except OSError:
        return False


def _gv_sibling_roots() -> list[tuple[str, Path]]:
    """(process_tag, generations_root) for every poetry process on this box,
    ordered poetry-1, poetry-2, ...

    The 8 poetry flasks live in FOUR separate processes, each with its own
    WORMLET_DATA_DIR (data/poetry-N), so GENERATIONS_ROOT only ever sees the 2
    flasks belonging to THIS process — which is why the generations tab could
    only ever page through flasks 1-2. The four data dirs are siblings on one
    filesystem and these endpoints are read-only, so the viewer can simply read
    across all of them.

    Returns [] when this process isn't a poetry process (experiment-mode runs
    have their own data dir and should stay scoped to it)."""
    data_root = _GV_ROOT.parent                     # .../data/poetry-N
    if not data_root.name.startswith("poetry-"):
        return []
    parent = data_root.parent                       # .../data
    if not parent.is_dir():
        return []
    out = []
    for d in sorted(parent.glob("poetry-*")):
        gens = d / "generations"
        if gens.is_dir():
            out.append((d.name, gens))
    return out


def _gv_flask_map() -> dict[str, Path]:
    """name -> flask directory, for every flask this viewer can show.

    Single-process/experiment runs keep bare names ('flask_1', 'words'). A
    poetry process additionally exposes every sibling process's flasks under a
    qualified 'poetry-N:flask_M' name, so all 8 are reachable from any of the
    four ports. Bare local names are kept as aliases so existing links and the
    board-publish paths don't break.

    The separator is ':' and NOT '/': these names travel as a single path
    segment in /api/generations/{flask}/{gen}, so a slash would be parsed as a
    route separator (the endpoint 422s / 404s). ':' is legal in a path segment
    per RFC 3986 §3.3."""
    out: dict[str, Path] = {}
    if _GV_ROOT.is_dir():
        for d in sorted(_GV_ROOT.iterdir()):
            if _gv_is_flask_dir(d):
                out[d.name] = d
    for tag, root in _gv_sibling_roots():
        for d in sorted(root.iterdir()):
            if _gv_is_flask_dir(d):
                out[f"{tag}{FLASK_SEP}{d.name}"] = d
    return out


def _gv_flask_names() -> list[str]:
    """Every flask-shaped subdir of GENERATIONS_ROOT — prod's flask_1.. AND
    any experiment-mode group (e.g. 'words', 'nouns'). Skips 'meta' (the
    meta-gardener's logs) and anything that doesn't contain gen-NNNN dirs.

    When the sibling poetry dirs are visible, the qualified names are returned
    INSTEAD of the bare local ones, so the dropdown lists each flask once."""
    m = _gv_flask_map()
    qualified = sorted(k for k in m if FLASK_SEP in k)
    if qualified:
        return qualified
    return sorted(m)


def _gv_dir(flask: str) -> Path:
    """Resolve a flask name from the URL to its directory.

    Validated against the enumerated map rather than joined onto a root, so a
    crafted name ('../..') can never escape — an unknown name resolves to a
    non-existent path and every endpoint already 404s on that."""
    hit = _gv_flask_map().get(flask)
    return hit if hit is not None else _GV_ROOT / "__unknown__"


# --- Graveyard -------------------------------------------------------------
#
# Every worm that has starved is recorded in deaths.jsonl (one JSON object per
# death, written post-mortem by _log_death). The graveyard pairs each record
# with the best thing that worm ever wrote, so a death reads as an obituary
# rather than a row in a log.

def _gv_flask_roots() -> list[tuple[str, Path, Path]]:
    """(flask name, generations dir, live flask dir) for every flask this
    process can see, its own and its siblings'.

    deaths.jsonl lives in the LIVE tree (<data>/flasks/<flask>) while the
    judged poems live in the generations tree (<data>/generations/<flask>) —
    hence both paths. The union of the two trees, not just the generations
    map: a flask can have deaths before it has ever completed a generation,
    and burying those worms unnamed would be the wrong way round."""
    out: dict[str, tuple[Path, Path]] = {}
    for name, gen_dir in _gv_flask_map().items():
        # <data>/generations/<flask> -> <data>/flasks/<flask>
        out[name] = (gen_dir, gen_dir.parent.parent / "flasks" / gen_dir.name)
    live_root = _GV_ROOT.parent / "flasks"
    if live_root.is_dir():
        for d in live_root.iterdir():
            if d.is_dir() and d.name not in out:
                out[d.name] = (_GV_ROOT / d.name, d)
    return [(k, v[0], v[1]) for k, v in sorted(out.items())]


def _best_window(gen_dir: Path, worm: str, generation: int) -> dict | None:
    """The judge's favourite passage from this worm's poem in `generation`.

    scores.jsonl carries every scored window with its emotional and coherence
    ratings, so "most poetic" needs no new judgement from us — it is the one
    the critic already rated highest."""
    path = gen_dir / f"gen-{generation:04d}" / worm / "scores.jsonl"
    best = None
    try:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            score = (rec.get("emotional", 0) or 0) + (rec.get("coherence", 0) or 0)
            if best is None or score > best[0]:
                best = (score, rec)
    except OSError:
        return None
    if best is None:
        return None
    _, rec = best
    return {
        "tokens": rec.get("tokens", []),
        "emotional": rec.get("emotional", 0),
        "coherence": rec.get("coherence", 0),
        "generation": generation,
    }


# Words to show when nothing this worm wrote was ever judged.
_FINAL_LINES_WORDS = 24


def _epitaph(gen_dir: Path, live_dir: Path, worm: str, generation: int) -> dict | None:
    """The best lines this worm ever wrote, by the judge where possible.

    Most deaths happen in the generation currently running, which the judge
    only scores at rollover — so the obvious lookup finds nothing for exactly
    the worms whose graves are newest. Hence the chain:

      1. the judge's favourite window from the generation it died in;
      2. its favourite from the most recent EARLIER generation this worm was
         scored in (a fond line, honestly labelled with when it wrote it);
      3. the tail of the poem it was writing when it died — unjudged, but it
         always exists and it is the last thing the worm did.

    `source` says which, so the page can never imply the critic praised lines
    it never saw."""
    hit = _best_window(gen_dir, worm, generation)
    if hit:
        return dict(hit, source="judged")
    for n in sorted(_gv_gen_nums(gen_dir), reverse=True):
        if n >= generation:
            continue
        hit = _best_window(gen_dir, worm, n)
        if hit:
            return dict(hit, source="judged-earlier")
    try:
        words = (live_dir / worm / "poem.txt").read_text().split()
    except OSError:
        return None
    if not words:
        return None
    return {"tokens": words[-_FINAL_LINES_WORDS:], "emotional": None,
            "coherence": None, "generation": generation, "source": "final-lines"}


def _grave_corpus(gen_dir: Path, generation: int, local_flask: str) -> str:
    """Which text this worm was eating.

    metadata.json for the generation it died in is the authority, but the
    CURRENT generation has none — it is only written at rollover, and that is
    where the newest deaths are. So: that generation, then the most recent
    generation that does have metadata, then this process's env (which knows
    its own flasks only), then hamlet."""
    for n in [generation] + sorted(_gv_gen_nums(gen_dir), reverse=True):
        meta = _gv_read_json(gen_dir / f"gen-{n:04d}" / "metadata.json", {}) or {}
        if meta.get("corpus"):
            return meta["corpus"]
    return _corpus_title(local_flask) or "hamlet"


@app.get("/api/graveyard")
async def api_graveyard(limit: int = 200):
    """Every recorded death, newest first, with an epitaph.

    Reads only files that already exist — deaths.jsonl for the record and
    scores.jsonl for the lines — so it costs nothing to the sim and works for
    lineages that ended long ago."""
    graves = []
    for name, gen_dir, live_dir in _gv_flask_roots():
        deaths = live_dir / "deaths.jsonl"
        try:
            lines = deaths.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            gen = rec.get("generation", 0)
            worm = rec.get("worm", "?")
            plast = rec.get("plasticity") or {}
            graves.append({
                "flask": name,
                "flask_label": _gv_label(name),
                "corpus": _grave_corpus(gen_dir, gen, rec.get("flask") or ""),
                "worm": worm,
                "generation": gen,
                "died_at": rec.get("ts"),
                "cause": rec.get("cause", "starvation"),
                "words_eaten": rec.get("word_count", 0),
                # Sim seconds, not wallclock: how long the fast lasted.
                "starved_s": rec.get("starved_s"),
                "lived_ticks": rec.get("died_at_tick"),
                "where": [rec.get("x"), rec.get("y")],
                # The last five words it ever ate. Straight from the record —
                # present even for a death the judge never scored.
                "last_words": rec.get("recent_eaten") or [],
                "epitaph": _epitaph(gen_dir, live_dir, worm, gen),
                # Carried because it is the readable half of the spin story:
                # a worm with every plastic edge pinned at the cap was not
                # steering by the time it died.
                "plasticity_capped": plast.get("capped"),
                "plasticity_edges": plast.get("edges"),
            })
    # Newest first; records without a timestamp sort last rather than crash.
    graves.sort(key=lambda g: g.get("died_at") or "", reverse=True)
    return JSONResponse({"total": len(graves), "graves": graves[:max(0, limit)]})


def _gv_summary(flask: str, n: int) -> dict | None:
    """Per-gen summary used by the existing best/avg/sigma charts. Reads
    metadata.json (prod) or metrics.json (experiment mode) — they share
    the same headline fields."""
    gen_dir = _gv_dir(flask) / f"gen-{n:04d}"
    meta = _gv_read_json(gen_dir / "metadata.json")
    if meta is None:
        # Experiment-mode generation: metrics.json holds the same headline data.
        meta = _gv_read_json(gen_dir / "metrics.json")
    if meta is None:
        return None
    worms = []
    # Prod writes per-worm subdirs with fitness.json; experiment mode rolls
    # per-worm data into metrics.json["per_worm"]. Handle both.
    per_worm = meta.get("per_worm")
    if per_worm:
        for r in per_worm:
            worms.append({
                "name": r.get("name", "?"),
                "fitness": r.get("fitness", 0.0),
                "words_eaten": r.get("words_eaten", 0),
            })
    else:
        for wd in sorted(gen_dir.iterdir()):
            if not wd.is_dir():
                continue
            fit = _gv_read_json(wd / "fitness.json", {}) or {}
            worms.append({
                "name": wd.name,
                "fitness": fit.get("fitness", 0.0),
                "windows_scored": fit.get("windows_scored", 0),
            })
    ranks = meta.get("ranks")
    if not ranks and per_worm:
        ranks = [r["name"] for r in sorted(per_worm, key=lambda r: r.get("rank", 999))]
    # Aggregate POS counts across all worms for this gen (experiment mode only).
    pos_totals: dict[str, int] = {}
    for r in per_worm or []:
        for tag, c in (r.get("pos_breakdown") or {}).items():
            pos_totals[tag] = pos_totals.get(tag, 0) + int(c)
    return {
        "generation": meta.get("generation", n),
        "best_score": meta.get("best_score", 0.0),
        "avg_score": meta.get("avg_score", 0.0),
        "sigma_used": meta.get("sigma_used", 0.0),
        "ranks": ranks or [],
        "worms": worms,
        "experiment_mode": meta.get("experiment_mode"),
        "per_worm": per_worm or [],
        "next_gen_lineage": meta.get("next_gen_lineage") or [],
        "pos_totals": pos_totals,
    }


@app.get("/generations")
async def generations_page(request: Request):
    return ui_variant.page(request, "generations.html")


def _gv_label(name: str) -> str:
    """Display name: 'poetry-2:flask_1' -> 'flask 3 · poetry-2'. Numbers the
    flasks globally 1..8 so the dropdown reads as the whole poetry run rather
    than four independent pairs of flask_1/flask_2."""
    if FLASK_SEP not in name:
        return name
    tag, local = name.split(FLASK_SEP, 1)
    try:
        proc = int(tag.rsplit("-", 1)[1])
        idx = int(local.rsplit("_", 1)[1])
        return f"flask {(proc - 1) * 2 + idx} · {tag}"
    except (ValueError, IndexError):
        return name


@app.get("/api/generations")
async def api_generations_index():
    flasks = []
    for name in _gv_flask_names():
        d = _gv_dir(name)
        state = _gv_read_json(d / "state.json", {}) or {}
        nums = _gv_gen_nums(d)
        flasks.append({
            "name": name,
            "label": _gv_label(name),
            "current_generation": state.get("generation", nums[-1] if nums else 0),
            "n_generations": len(nums),
            # The σ-control A/B assigns one scheme per poetry process, so
            # surfacing it here is what lets the dropdown answer "is the
            # frozen-σ arm actually doing anything?"
            "sigma": state.get("sigma"),
            "sigma_scheme": _gv_read_json(
                d / f"gen-{nums[-1]:04d}" / "metadata.json", {}
            ).get("sigma_scheme") if nums else None,
            # Corpus title for the page header. Local flasks resolve via env
            # config; for gen>=1 the metadata.json provenance wins (works for
            # sibling dirs too, where this process has no env knowledge).
            "corpus": (_gv_read_json(
                d / f"gen-{nums[-1]:04d}" / "metadata.json", {}
            ).get("corpus") if nums else None) or _corpus_title(name),
        })
    return JSONResponse({"flasks": flasks})


@app.get("/api/generations/meta/index")
async def api_generations_meta_index():
    meta_root = _GV_ROOT / "meta"
    epochs = []
    for n in sorted(_gv_gen_nums(meta_root), reverse=True):
        gen_dir = meta_root / f"gen-{n:04d}"
        winner = _gv_read_json(gen_dir / "winner.json", {}) or {}
        entry = {
            "epoch": winner.get("epoch", n),
            "winner": ({
                "flask": winner.get("flask"),
                "worm": winner.get("worm"),
                "score": winner.get("fitness", 0.0),
            } if winner else None),
        }
        if (gen_dir / "gardeners_log.md").exists():
            entry["log"] = (gen_dir / "gardeners_log.md").read_text()
        elif (gen_dir / "gardeners_log.skipped").exists():
            entry["log_skipped"] = True
        epochs.append(entry)
    return JSONResponse({"epochs": epochs})


@app.get("/api/generations/{flask}/{gen}/metrics")
async def api_generations_metrics(flask: str, gen: int):
    """Full experiment-mode metrics.json for one generation. Drives the new
    per-worm lineage and POS-breakdown charts. Returns 404 for prod-format
    generations (those use the worm-detail endpoint above)."""
    p = _gv_dir(flask) / f"gen-{gen:04d}" / "metrics.json"
    if not p.exists():
        return JSONResponse({"error": "no metrics.json"}, status_code=404)
    return JSONResponse(_gv_read_json(p, {}))


@app.get("/api/generations/{flask}/weights/trajectory")
async def api_generations_trajectory(flask: str, top_n: int = 64):
    flask_dir = _gv_dir(flask)
    per_gen = []  # [(gen_num, flat_weights_dict)]
    for n in _gv_gen_nums(flask_dir):
        gen_dir = flask_dir / f"gen-{n:04d}"
        sel = _gv_read_json(gen_dir / "selection.json", {}) or {}
        winner = sel.get("winner")
        wpath = (gen_dir / winner / "weights.json") if winner else None
        if not (wpath and wpath.exists()):
            cand = [d for d in gen_dir.iterdir()
                    if d.is_dir() and (d / "weights.json").exists()]
            wpath = (cand[0] / "weights.json") if cand else None
        if not wpath or not wpath.exists():
            continue
        w = _gv_read_json(wpath, {}) or {}
        flat = {}
        for src, tgts in w.items():
            if isinstance(tgts, dict):
                for tgt, val in tgts.items():
                    flat[f"{src}→{tgt}"] = val
        if flat:
            per_gen.append((n, flat))
    if not per_gen:
        return JSONResponse({"keys": [], "trajectory": []})
    last_flat = per_gen[-1][1]
    keys = sorted(last_flat, key=lambda k: abs(last_flat.get(k, 0)), reverse=True)[:top_n]
    trajectory = [{"weights": [fl.get(k, 0) for k in keys]} for (_, fl) in per_gen]
    return JSONResponse({"keys": keys, "trajectory": trajectory})


@app.get("/api/generations/{flask}")
async def api_generations_flask(flask: str, limit: int = 500):
    flask_dir = _gv_dir(flask)
    if not flask_dir.is_dir():
        return JSONResponse({"total": 0, "generations": []})
    nums = _gv_gen_nums(flask_dir)
    newest = list(reversed(nums))[:max(0, limit)]
    gens = [s for n in newest if (s := _gv_summary(flask, n)) is not None]
    return JSONResponse({"total": len(nums), "generations": gens})


@app.get("/api/generations/{flask}/{gen}")
async def api_generations_detail(flask: str, gen: int):
    gen_dir = _gv_dir(flask) / f"gen-{gen:04d}"
    if not gen_dir.is_dir():
        return JSONResponse({"error": "not found"}, status_code=404)
    meta = _gv_read_json(gen_dir / "metadata.json", {}) or {}
    out: dict = {"summary": {"ranks": meta.get("ranks", [])}, "worms": []}
    if (gen_dir / "gardeners_log.md").exists():
        out["log"] = (gen_dir / "gardeners_log.md").read_text()
    elif (gen_dir / "gardeners_log.skipped").exists():
        out["log_skipped"] = True
    for wd in sorted(gen_dir.iterdir()):
        if not wd.is_dir():
            continue
        poem = ""
        if (wd / "poem_clean.txt").exists():
            poem = (wd / "poem_clean.txt").read_text()
        windows = []
        sj = wd / "scores.jsonl"
        if sj.exists():
            for line in sj.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                emo = rec.get("emotional", 0)
                coh = rec.get("coherence", 0)
                windows.append({
                    "emotional": emo,
                    "coherence": coh,
                    "quality": emo + coh,
                    "tokens": rec.get("tokens", []),
                })
        out["worms"].append({
            "name": wd.name,
            "poem_clean": poem,
            "scored_windows": windows,
        })
    return JSONResponse(out)


# --- WebSockets ---

@app.websocket("/ws/overview")
async def ws_overview(ws: WebSocket):
    await ws.accept()
    OVERVIEW_CLIENTS.add(ws)
    try:
        await ws.send_text(json.dumps(_overview_payload()))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        OVERVIEW_CLIENTS.discard(ws)


@app.websocket("/ws/focus/{flask}/{name}")
async def ws_focus_flask(ws: WebSocket, flask: str, name: str):
    w = _find_worm(flask, name)
    if w is None:
        await ws.close(code=4004)
        return
    key = _focus_key(flask, name)
    await ws.accept()
    FOCUS_CLIENTS.setdefault(key, set()).add(ws)
    try:
        await ws.send_text(json.dumps(_focus_payload(w, flask)))
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        FOCUS_CLIENTS.get(key, set()).discard(ws)


@app.websocket("/ws/poems")
async def ws_poems(ws: WebSocket):
    await ws.accept()
    POEM_CLIENTS.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        POEM_CLIENTS.discard(ws)


# --- Debug door ---

def _get_worm_or_404(name: str) -> Worm:
    """Legacy debug-door lookup by bare worm name. In multi-flask mode
    'Alice' exists in every flask — we return the first match. Use
    /debug/<flask>/<name>/... routes if you need to target a specific
    flask. The debug door is operator-only via the bearer token, so this
    ambiguity is acceptable."""
    for (_flask, wname), w in WORM_BY_KEY.items():
        if wname == name:
            return w
    raise HTTPException(404, "unknown worm")


@app.post("/debug/{name}/pause", dependencies=[Depends(require_debug)])
async def debug_pause(name: str, request: Request):
    w = _get_worm_or_404(name)
    body = await request.json() if (await request.body()) else {}
    w.world.paused = bool(body.get("paused", True))
    return {"name": name, "paused": w.world.paused}


@app.post("/debug/{name}/reset", dependencies=[Depends(require_debug)])
async def debug_reset(name: str):
    w = _get_worm_or_404(name)
    reset_worm(w)
    return {"name": name, "reset": True}


@app.post("/debug/{name}/set_head", dependencies=[Depends(require_debug)])
async def debug_set_head(name: str, request: Request):
    w = _get_worm_or_404(name)
    body = await request.json()
    w.world.worm.target_x = float(body["x"])
    w.world.worm.target_y = float(body["y"])
    w.world.worm.facing_dir = float(body.get("facing", 0.0))
    return {"name": name, "head": [w.world.worm.target_x, w.world.worm.target_y]}


@app.post("/debug/{name}/add_food", dependencies=[Depends(require_debug)])
async def debug_add_food(name: str, request: Request):
    w = _get_worm_or_404(name)
    body = await request.json()
    w.world.add_food(float(body["x"]), float(body["y"]))
    return {"name": name, "ok": True}


def _deep_type_histogram(top: int) -> list[tuple[str, int]]:
    """Full heap walk: every gc-tracked object, counted by type name. Runs in a
    worker thread (see debug_objects) because it is O(heap) and this process
    carries a multi-GB one."""
    counts = collections.Counter(type(o).__name__ for o in gc.get_objects())
    return counts.most_common(top)


@app.get("/debug/objects", dependencies=[Depends(require_debug)])
async def debug_objects(deep: int = 0, top: int = 40):
    """Memory census for the long-run RSS climb (~MB/day, tick rate flat, so
    it is pure retention rather than a growing per-tick cost).

    The decisive number is `worlds.live` vs `worlds.expected`. The rollover
    rebuilds every World once per generation, so they should stay equal. If
    `live` climbs, the previous generations' Worlds are still referenced and
    the leak is in whatever holds them; if it stays flat while RSS climbs, the
    growth is NOT retained Worlds and the next step is tracemalloc / native
    allocator territory.

    Cheap by default: dict lengths and gc counters only, no heap walk. Pass
    `?deep=1` for the by-type histogram, which walks the whole heap.

    WARNING on deep=1: _start_tick_watchdog kills this process if
    WORMS[0].world.tick_count stalls for 20s, and it reads tick_count
    directly, so _generation_keepalive does NOT cover it. The walk is
    therefore dispatched to a worker thread to keep the event loop (and the
    sim) running. It is still GIL-heavy — use it sparingly, and not while a
    rollover is in flight."""
    out: dict = {
        "worlds": {
            # WeakValueDictionary — collected Worlds drop out on their own.
            "live": len(LIVE_WORLDS),
            "expected": len(WORMS),
        },
        "globals": {
            "WORMS": len(WORMS),
            "WORM_BY_KEY": len(WORM_BY_KEY),
            "FLASKS": len(FLASKS),
            "OVERVIEW_CLIENTS": len(OVERVIEW_CLIENTS),
            "POEM_CLIENTS": len(POEM_CLIENTS),
            # keys are never popped, only their sets drained — bounded by the
            # flask/worm namespace, listed here so it can be ruled out on sight.
            "FOCUS_CLIENTS": len(FOCUS_CLIENTS),
        },
        "gc": {
            "counts": gc.get_count(),
            "collected_per_gen": [s["collected"] for s in gc.get_stats()],
            # Non-zero means objects the collector could not free (e.g. cycles
            # through __del__) are piling up — a leak in its own right.
            "uncollectable": len(gc.garbage),
        },
        "generation": (FLASKS[0].state.generation
                       if FLASKS and FLASKS[0].state else None),
    }
    if deep:
        out["by_type"] = await asyncio.to_thread(_deep_type_histogram, top)
    return out


# Static viewer files (JS/CSS) — mounted under /static so / and /ws take precedence.
# One mount per UI variant (/static/classic, /static/vivarium) plus a bare
# /static alias for the process default; see server/ui_variant.py.
ui_variant.mount_all(app)

# Board publish tree — the per-generation winning-worm bundles the ESP32 boards
# pull over the tunnel (see server/board_publish.py). All poetry processes mount
# the same shared dir, so any process can serve any other's subtree. The dir is
# created here so the mount succeeds even before the first generation publishes.
from server.board_publish import BOARD_PUBLISH_DIR  # noqa: E402
try:
    BOARD_PUBLISH_DIR.mkdir(parents=True, exist_ok=True)
except PermissionError:
    # Dev boxes can't create the prod default under /home/web; the mount
    # guard below just skips /board. Prod and the jail set their own dir.
    pass
# Guard: the publish dir may not exist or be readable (dev boxes; the jail
# blocks board egress anyway). Serving without /board beats failing import —
# this was the last blocker to running the route tests outside prod.
try:
    if BOARD_PUBLISH_DIR.is_dir():
        app.mount("/board", StaticFiles(directory=str(BOARD_PUBLISH_DIR)), name="board")
except PermissionError:
    pass
