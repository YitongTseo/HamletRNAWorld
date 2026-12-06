# HamletRNAWorld — working notes for Claude

Read this first. It is the accumulated set of things that are easy to get
wrong here, most of which were learned by getting them wrong.

New to the repo and trying to get it running? → **`v7/docs/SETUP.md`**
Want to know how the simulation works? → **`v7/docs/ARCHITECTURE.md`**

## What this is

An art/research simulation. A population of simulated *C. elegans* worms whose
300-neuron connectomes drive a body crawling over a scrolling field of words
from **Hamlet**. A worm "eats" a word by touching it; the eaten words are its
poem. Each on-screen word emits a 12-channel chemosensory signal into the
worm's amphid neurons, so the worm *tastes* meaning and steers toward it. The
connectome weights evolve under a Natural Evolution Strategy, judged for poetic
quality by a Claude model.

Public site: **https://wordswordsworms.org**

## Hard rules

1. **`v1`..`v7` are evolutionary snapshots. Never modify an older version.**
   Each forks its predecessor. **v7 is active.** v6 is kept runnable as the
   comparison baseline — treat it as read-only.

2. **Git was made CODE-ONLY in July, and this host re-enabled data commits.**
   Four servers racing to push per-generation artifacts to one branch failed
   non-fast-forward and bloated history with ~19M lines of JSON. Since
   2026-10-11 all four poetry processes run on ONE host (wormfarm2), which is
   the only pusher to `main`, and an untracked `zz-git.conf` drop-in sets
   `WORMLET_GIT_COMMIT=1`: each process commits + pushes its
   `data/poetry-N/generations/` once per epoch. Board publishing has never
   worked on this host (it wants an `embedder.json` the UMAP flasks don't
   write), so these commits are the only off-box copy of generation data.

3. **Do NOT `git rm` or `git reset` the `data/` files that are still tracked**
   from before that change. They exist *only on this disk* and are waiting on
   an off-disk backup. When the generation purge deletes one, leave the
   deletion unstaged.
   **2026-12-06 history rewrite:** a failed-rollover loop (judge out of
   credit) committed the same four `winner.json` files ~98k times on
   origin/main and ~196k more locally. `main` was rebuilt and force-pushed
   keeping every commit that changed anything else (incl. the three purge
   commits inside the junk range), so the new tip differs from the old only
   in four winner.json timestamps. Both old tips are in
   `~/hamlet-junk-backup.bundle` (refs in `~/hamlet-junk-refs.txt`). Any other
   clone must `git fetch && git reset --hard origin/main`. No unpushed data
   commits remained — all real ones had already reached origin.

4. **There is no pytest in the venv.** Run tests with (from `v7/`):
   ```
   ./.venv/bin/python tests/run_all.py            # all — 210 tests
   ./.venv/bin/python tests/run_all.py evolution  # substring filter
   ```
   On the Linux server the venv is `/home/web/.venv/bin/python` instead.
   **Use the venv, not the system python.** `nltk` and `fastapi` live only in
   the venv, and `run_all.py` reports a module that fails to import as a
   *failure* rather than an error — bare `python3 tests/run_all.py` on the
   FreeBSD host silently reports 96/115 with 19 modules "failing" for no
   reason but the interpreter. The venv also carries the vendored
   `nltk_data`, so no corpus download is needed.
   Several test modules are pytest-style with no `__main__` block, so running
   them directly executes **nothing and exits 0**. `run_all.py` imports each
   module and calls every `test_*` function. Don't trust a bare
   `python tests/test_foo.py` that prints nothing.

5. **`/home/web/.wormlet.env` must stay secrets-only** (`ANTHROPIC_API_KEY`,
   `WORMLET_DEBUG_SECRET`). systemd's `EnvironmentFile=` *shadows* `Environment=`,
   so any operational var in there silently overrides every unit file.

6. **Anthropic structured-output schemas reject `maxItems` / `minItems` /
   `minimum` / `maximum` / `minLength`.** Enforce bounds in the prompt and
   client-side, not in the schema, or the call 400s.

## Analysing whether the worms are learning

**Run the elite-vs-fresh test FIRST, before reading any fitness trend.**
`N_ELITES` genomes are carried into the next generation *verbatim*, into slots
0..N_ELITES-1 of the flask's worm lineup (`WORMLET_FLASK_WORM_NAMES` order);
the remaining slots are fresh mutants. So a top-ranked genome, unchanged,
should beat a brand-new random mutation. Measured on `data-trio-4`
gens 1-153 (3 flasks, 459 generation-observations, 2026-09-01):

    Cohen's d = -0.009,  95% CI [-0.080, +0.061]

Zero, bounded tight. Consecutive-generation rank correlation was ~0 in every
15-generation block of all three flasks, and the top-ranked worm changed in
~90% of generations though 5 of 7 genomes were unchanged. The same null held
for **tokens eaten** (d = +0.068), a purely behavioural measure the judge never
touches — so it was never only judge noise. **Nothing downstream of this
number means anything while it is zero**: the NES gradient, σ control and every
fitness curve are all fitted to noise. Two mechanical causes were found and
fixed on 2026-09-01 (see Current state); re-run the test before believing any
trend recorded after that date.

**A step change that appears in all flasks at once is the judge, never
evolution** — three independent lineages on three texts cannot move together.
Fingerprint which model scored a generation by counting windows where
emotional AND coherence are both multiples of 5: qwen2.5:14b ≈ 28-32%
(round-number bias, modes 35/25/45, ~40% more generous); Claude Haiku ≈ 3%
(chance level, modes 28/24/22). On `data-trio-4` the lineage silently crossed
that boundary four times before the judge was pinned to one backend.

**Fitness regime changed 2026-08-15** (`fitness.json` carries `window_floor`
when the new regime scored it): it is now the per-window MEAN with the divisor
floored at 12, so volume no longer pays — hunger enforces eating instead.
**Every generation scored before then used a SUM over judged windows, which
rewarded eating VOLUME.** When analysing old generations, always normalise by
`windows_scored` before concluding anything about poem quality; a flask could
gain fitness purely by eating more. Never compare fitness values across the
regime boundary.

Also check for scoring-regime changes before reading a trend: `GAMMA` changed
2.5 → 1.5 at v6 generation 13 and jumped fitness 3.7 → 27.3 in a single
generation. Several "learning" curves in this project's history are config
changes or degenerate exploits, not learning. Per-worm fitness lives at
`data/<datadir>/generations/<flask>/gen-NNNN/<worm>/fitness.json`; σ and the
σ-scheme are in that generation's `metadata.json`; the parent step size is
`delta_norm` in `selection.json`.

`WORMLET_JUDGE_SAMPLE_FRACTION` is read at import (`server/judge.py`) and
nothing on disk records what a generation was judged under, so a host running a
non-default fraction produces fitness that looks comparable and is not. Check
the unit's environment, not just the code, before comparing flasks.

## Current state (2026-08-13)

- **Common random numbers since 2026-09-01** (`WORMLET_COMMON_SEED=1`, the
  default; `0` restores the old behaviour for an A/B). Every worm in a flask
  now shares one seed per generation. The seed's entire influence on a life is
  `Connectome.rand_excite()` — one draw of 40 random neurons kicked at birth —
  plus the body's initial pose; the text scroller takes no rng, so worms
  already read an identical word stream. Giving each worm its own seed
  therefore did nothing except hand each genome a different random kick into a
  chaotic 300-neuron network, confounded with the genome in every comparison
  the NES made. **`seed.txt` was write-only until the same date** — every
  loader recomputed the birth seed from the worm's index and discarded the
  persisted value, so the LCG chain reset on every restart and a worm's *slot*,
  not its genome, permanently owned a birth kick. The per-generation `seed.txt`
  under `generations/<flask>/gen-NNNN/<worm>/` is therefore WRONG for any
  generation after a restart and before 2026-09-01; don't reconstruct an old
  life from it. This is the leading suspect for the d=-0.009 elite result
  above. **Untested in production as of this writing** — verify after the
  first rollover that all worms in a flask report the same `seed` in
  `/api/worms`, then re-run the elite-vs-fresh test.
- **The search space is maskable** (`WORMLET_EVOLVE_MASK`, default `all`).
  `chemo` freezes everything but the 228 synapses leaving the 24 amphid
  neurons; `chemo2` also keeps the first interneuron layer (1,417). The
  arithmetic behind it is sound: an ES gradient from λ children in d dimensions
  aligns with the true gradient by ~√(λ/d), so at the full genome with 5 fresh
  children that is **0.037** — every step is 96% random — against 0.059 for
  `chemo2` and **0.148** for `chemo`.
  **Measured 2026-09-05, and it does NOT deliver: do not put `chemo` on a live
  lineage.** In the host control A/B on a noise-free objective, `all` learned
  (score 9.70 → 39.60 over 1,075 generations, p<0.0001) and `chemo` moved
  nothing at all in 1,068 (p=0.52). A 4× better-aligned gradient onto a
  subspace the objective does not reward is still zero: the objective was
  `score_nouns`, a COUNT, so all the reward lay in eating MORE (words/life
  28.9 → 175.6) and none in eating BETTER (noun share 23.6% → 23.1%, base rate
  22.6%). Freezing the motor circuitry froze the only direction that paid.
  Masking is worth re-testing only under an objective that pays for
  selectivity — that is arm D of the 2×2 in `run-control.sh`. The `_lifelike`
  rule genes are always evolvable.
  Masking happens by projecting into the subspace *inside* `evolve_generation`,
  so `sample_eps`, the multivariate-t score (which divides by d) and the trust
  region (σ√d) all see the true size — masking eps after the fact would leave
  all three scaled to d=3,689. eps is still persisted full length, so switching
  the mask mid-lineage cannot cause a length mismatch, and elites carry their
  own frozen half rather than the parent's. `all` returns None, not an all-True
  mask, so the default path is byte-identical to before it existed.
- **The judge is LOCAL since 2026-12-06** (`judge.conf` drop-in,
  `WORMLET_JUDGE_BACKEND=local`, `server/local_judge.py`). The Anthropic
  credit ran out ~2026-11-10; every rollover after that aborted on the
  all-zero guard and evolution silently stopped on all four units for ~4
  weeks (poetry-1/3 at gen 192). The local judge scores EVERY window by
  corpus POS-trigram fit (coherence) and adjacent-word semantic relatedness
  (stored in the `emotional` field). It is not a Haiku proxy: against 58,921
  Haiku-rated windows no mechanical feature reached |rho| 0.1. **Fitness
  before and after the switch is two different critics.** The meta-gardener
  is off (`WORMLET_GARDENER=0`). Also fixed: a rollover in which no flask
  succeeded used to re-commit the previous epoch's winner on every ~12 s
  retry — ~98k junk "epoch NNNN" commits reached origin/main.
- **One judge, always** (`WORMLET_JUDGE_BACKEND=anthropic`, no fallback). The
  qwen-primary/Haiku-fallback pair spliced the lineage across two critics every
  time the gaming PC slept. qwen is not the better judge — measured elite
  advantage d=-0.043 under qwen, +0.119 under Haiku, neither significant; it is
  simply more generous. Haiku is always awake, which is what a lineage needs.
- **Judge sampling is env-tunable** (`WORMLET_JUDGE_SAMPLE_FRACTION`, default
  0.25). 1.0 scores every window and removes which-windows-drawn variance, at
  ~4× the judge tokens. Try common random numbers first — changing both at once
  tells you nothing about either.
- **σ sits at the `SIGMA_MAX=3.0` cap and this diagnoses NOTHING on its own.**
  Rechenberg's 1/5 rule grows σ whenever more than 1/5 of fresh children beat
  the incumbent, which happens both on a coin-flip fitness signal *and* on an
  easy slope. It was previously written up here as a symptom of noise; that
  inference was **refuted on 2026-09-05** by control arm A, which pinned at 3.0
  with mean success 0.49 *while* learning at p<0.0001. Use elite-vs-fresh d and
  the fitness heritability r instead — those separate the two cases, σ does
  not. (The 2026-08-22 pinning did have a real aggravating cause: a 7-worm
  flask with `N_ELITES` still at 5 leaves **2 fresh children**, so the success
  rate could only be 0, 0.5 or 1.0 and anything but 0/2 grew σ. Back to 10
  worms / 5 children on 2026-09-01.)
- **Hunger and death are inert in practice.** Satiety sits at 0.96 and
  `wormlet_alive` has been 1.0 continuously since 2026-08-15 — zero worms have
  ever starved, and `/api/graveyard` is empty. The claim below that "volume is
  enforced by hunger" is untrue in production: nothing enforces it. Meanwhile
  the `FITNESS_WINDOW_FLOOR=12` divisor still pays for volume in any flask
  eating *fewer* than 12 windows — the daodejing flask started at 8.4 and ate
  54% more over 153 generations, against +19%/+10% for the two already above
  the floor. That is the only direction selection has visibly moved.
- **Chemosensory encoder: frozen UMAP** (`WORMLET_ENCODER=umap`, the default).
  The v7 learned encoder is still present and tested under
  `WORMLET_ENCODER=learned`, but it went nearly blind in production — channel
  std 0.027 over the range 0.40-0.55, against UMAP's 0.131 over the full 0-1 —
  and its (1+1)-ES accepted 2-7 mutations in 101 generations.
- **PC11 is a deterministic POS grammar** (`server/pos_grammar.py`): an
  interpolated POS trigram over Hamlet's dialogue, max-normalised per context.
  Not learned.
- **The NES step is decoupled from σ.** It used to carry a `1/σ` factor while
  the sampling radius scaled with σ, so at σ=0.02 the parent stepped 43×
  further than it had sampled. Now the true natural gradient plus a trust
  region; step/sampling-radius is a constant 0.170 at every σ.
- **No repetition penalty.** Fitness is the judge's rating alone.
- **Fitness is quality-per-window since 2026-08-15** (mean with divisor
  floored at `FITNESS_WINDOW_FLOOR=12`). Volume is enforced by hunger
  (starvation), not by the judge. The lifelike lineage on droog
  (`data-lifelike-2`, flask_1) crossed the regime at gen 8.
- **Plasticity saturation is observable:** `plasticity_capped`/
  `plasticity_edges` in worm snapshots and `wormlet_plasticity_capped` in
  VictoriaMetrics. If capped/edges trends toward 1 across generations, the
  NES has found "pin everything at the cap" as a strategy and plasticity is
  an amplifier, not learning. **It did, at gen 3 of `data-trio-3`** (five of
  ten beowulf worms, `eta` +0.047 → +0.330 in one generation), and the
  worms crawled in circles.
- **The lifelike genes are LOG-SCALED time constants since 2026-08-16**, and
  every lineage was cold-started for it (`data-trio-4`). Before that they
  were linear numbers sharing the NES's single additive σ with the synapse
  weights: at σ=0.149 against a `baseline_pull` default of 0.02, **54% of
  all worm-generations sat pinned at zero forgetting and 33% at zero
  plasticity, from generation 1 in all three flasks** — the rule genes were
  never under selection, they were noise. Now the genome stores log(rate),
  so one σ is a ~16% change whatever the units (mutational effects on rates
  are multiplicative in nature), and zero is unreachable. Measured pinning
  after the change: 0%. Phenotype defaults are unchanged (`tau_forget_s`
  40 s = the STM equivalent for a 112-minute life).
- **Mutations are heavy-tailed since 2026-08-16** (`MUTATION_DF=3`,
  `server/evolution.py`): children are drawn from a Student-t, not a
  Gaussian, because measured mutational-effect distributions are L-shaped —
  mostly tiny, with a rare large tail — and a Gaussian makes neither, it
  makes middling changes to every coordinate every time. Same σ, same
  variance; P(|ε|>5σ) goes 0.000% → 0.285%. This is safe ONLY because the
  update now uses the sampling law's score function (`mutation_score`), not
  the raw perturbation: for a Gaussian the two are identical, for the t the
  score REDESCENDS, so a 10σ child informs the step a fifth as much as a 1σ
  one. `MUTATION_DF=inf` restores the Gaussian exactly and is how the A/B is
  written. The t is MULTIVARIATE — one chi-square scale per child, not per
  coordinate — because at d=3,696 per-coordinate tails vanish into
  concentration of measure: per-child ||ε||/√d spans 0.98-1.04 under a
  Gaussian, 0.91-2.90 under independent t, and 0.35-29.5 with a shared
  scale. The L-shape is a fact about individuals, not coordinates.
  **What is NOT modelled:** real mutations are also SPARSE (a handful of
  loci per genome per generation); dense perturbation of all ~3,700
  dimensions every generation is a deliberate compression of evolutionary
  time. Do not "fix" this: at a realistic few loci per child and ~6 fresh
  children a generation, each of the 3,689 weights would be touched well
  under once across a 100-generation run — the search would not move at
  all. Real evolution buys sparsity with population sizes of 10⁴-10⁶ and
  thousands of generations; this experiment has 10 worms and ~100.
- **The delta cap is PROPORTIONAL since 2026-08-16:**
  `|delta| <= min(DELTA_CAP, DELTA_CAP_FRAC * |w|)`, so a synapse may at
  most double and learning can't reorder the connectome. The old flat +10
  amplified the median synapse (|w| 2.0) 6x and the weakest 11x while the
  strongest moved 2.7x — saturation flattened every weight to magnitude
  ~10-12 and erased the structure. Measured at full saturation, same seed:
  drift/min 204 (flat) vs 985 (proportional), i.e. spinning on the spot
  versus travelling. `DELTA_CAP_FRAC = inf` restores the old rule exactly
  and is how the A/B is written in `tests/test_lifelike.py`.
- **Habituation is ON for poetry-1/2/3, off on poetry-4** (2026-09-01): per-neuron chemosensory adaptation — a static smell fades
  (subtractive EMA baseline, `adapt_rate` gene), silence recovers it, eating
  dishabituates (`dishab_relief` gene). Snapshot key `habituation` is the
  baseline L1: pinned at 0 across a lineage means adapt_rate evolved to 0.
  Like the other lifelike genes, only a cold-started lineage evolves the two
  new params — every existing lineage (including `data-lifelike-2`) runs the
  clipped defaults. **No longer true from 2026-09-21** — see the retrofit
  below.
- **Existing lineages now GAIN evolvable rule genes (2026-09-21).**
  `migrate_genome_layout()` came from main written against the old linear gene
  spec, and the merge kept the log-scaled one, so it referenced a name that no
  longer existed. Every rollover on poetry-1/2/3 would have raised inside the
  caller's try/except: state never written, corpus never reset, rollover
  re-firing forever — evolution stopped on three of four units while the logs
  said only "rollover raised; continuing". It is now ported to log
  coordinates, which means it WORKS: on their next rollover the eight poetry
  flasks get a `_lifelike` block appended to their genome (it sorts last, so
  no existing index moves), seeded at the current defaults in genome
  coordinates, with zero eps for the live children. Behaviour is continuous on
  the first generation and the rule genes drift from then on. **Expect a
  transient, and do not read the first few generations after the deploy as
  learning.**
- **API cost controls (2026-09-21).** Two changes, neither of which alters a
  single score: the meta-gardener runs every Nth epoch
  (`WORMLET_GARDENER_EVERY_N_EPOCHS=2` via `cost.conf`; a deferred epoch leaves
  a `gardeners_log.deferred`, which is NOT the gardener's own PASS), and its
  per-epoch context now carries a cache breakpoint, so its three rounds stop
  re-sending all 128 worms' metrics at full Opus price. The gardener is the
  expensive call, not the Haiku judge — measure before optimising the wrong
  one. **Judge sampling was deliberately left alone**: cutting windows is the
  obvious lever and it is the wrong one to pull right now, because it adds
  judge noise in the same generations CRN is removing it, and neither effect
  could then be read.
- **Open question, now with a measured answer:** neither v6 nor v7 has ever
  demonstrably learned to write better poetry once fitness is normalised by
  volume — and as of 2026-09-01 we know why it *couldn't*. Selection had no
  heritable signal to act on at all (elite-vs-fresh d=-0.009; see "Analysing
  whether the worms are learning" above), so every fix to the connectome,
  encoder or plasticity was downstream of a measurement that could not tell two
  genomes apart. Common random numbers and the single judge attack that
  directly. Whether they are enough is untested.
- The 8 live poetry flasks carry 101 generations of connectome evolved against
  the old near-blind smell field, so expect a transient.

## The two UIs

There are two complete viewer front-ends. `viewer/` is **classic** (black/
green, thumbnail-card overview) and is the default; `viewer_vivarium/` is the
2026-08 "Tobacco & Ochre" restyle. Pick with `WORMLET_UI=classic|vivarium`,
or per-request with `?ui=vivarium` on any page — no restart needed.

The whole switch is `server/ui_variant.py`. Page routes go through
`ui_variant.page()`, which rewrites `/static/` to `/static/<variant>/` as it
serves the HTML. **Never hardcode `/static/…` in a `.js` or `.css` file** —
`page()` only rewrites HTML, so such an asset silently loads from the default
variant, which looks fine in classic and breaks only under `?ui=vivarium`.
A test enforces this.

Six files are currently identical in both trees and must be edited in both:
`poems.js`, `focus/{dock,state,magnifier,panel-chrome,responsive}.js`. If that
list grows, promote them to a shared `viewer_common/`.

Design doc: `docs/superpowers/specs/2026-09-01-ui-variants-and-lifelike-relaunch-design.md`.

## Ops quick reference

Four systemd processes, 2 flasks × 16 worms each (8 flasks / 128 worms total),
each with its **own** `WORMLET_DATA_DIR`:

| unit | port | data dir | flasks |
|---|---|---|---|
| `wormlet-poetry-1` | 8000 | `data/poetry-1` | 1–2 |
| `wormlet-poetry-2` | 8010 | `data/poetry-2` | 3–4 |
| `wormlet-poetry-3` | 8020 | `data/poetry-3` | 5–6 |
| `wormlet-poetry-4` | 8030 | `data/poetry-4` | 7–8 |

Since 2026-09-01, poetry-1/2/3 run **lifelike mode** (`WORMLET_PLASTICITY`,
`WORMLET_HUNGER`, `WORMLET_HABITUATION` via a `lifelike.conf` drop-in) and
**poetry-4 is the stock control arm** — don't enable it there without
recording why. Worms can now starve to death on 1/2/3; watch
`deaths.jsonl` per flask. These lineages predate the feature, so their
`_lifelike` genes ran at clipped defaults — until the 2026-09-21 retrofit,
which appends the gene block on the next rollover for any flask with the
lifelike flags on. poetry-4 has them off, so it is untouched and stays the
control arm.

```bash
sudo -n systemctl restart wormlet-poetry-1        # canary one first
curl -s localhost:8000/healthz | python3 -m json.tool
sudo -n journalctl -u wormlet-poetry-1 -f
```

`/healthz` reports the live encoder mode — trust it over assumptions about
which code is loaded. Restarting is safe between rollovers: generations persist
on disk. Because the four processes have separate data dirs, the generations
viewer reads its siblings' dirs read-only to show all 8 flasks; flask ids are
`poetry-N:flask_M` and the separator **must not** be `/` or the
`/{flask}/{gen}` route swallows it.

## Style

Match the surrounding code: dense explanatory comments that say *why*,
especially recording what was measured and what was ruled out. This codebase
documents its own dead ends on purpose — keep that up.
