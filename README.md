# Sieve — a lexical memory retrieval system for memeval

Entry for make.fun's **"Memory Systems Challenge: Beat the Baselines on
memeval"** bounty
(https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7).

Sieve answers each retrieval query with the ranked evidence ids that
support it, or an empty result when nothing does. Python 3 standard
library only — no third-party packages, no model calls, no network, fully
deterministic.

## How it works

- **Hard eligibility filters first:** only the asking user's events, only
  `active` / `exploratory` status, nothing superseded or resolved, and
  the belief's scope must intersect the query's scope. Universal-scope
  beliefs never enter the answer.
- **Tier routing:** pinned facts, relevant beliefs and open questions are
  handled separately; only the `relevantBeliefs` tier is returned, because
  the gold rule for this bounty is that tier alone.
- **Scoring:** field-weighted BM25 over belief content, plus alias and
  canonical-name matching — exact, asymmetric prefix, and fuzzy
  matching (Damerau ≤ 1 where a substitution costs 2, so
  `eror`/`error` match but `mango`/`mongo` never do). There is no
  shared-prefix rule: a common prefix with neither token a prefix of
  the other (`component`/`compose`) matches nothing. Alias hits are
  phrase-aware: one word of a multi-word alias is not enough; a
  multi-word alias needs at least two of its words matched. A belief
  reaches the answer only on a strong signal: an alias/canonical
  match, at least two distinct query terms in its content, or a
  location-question bridge (a "which city" query plus a first-person
  relocation statement such as "I moved to X").
- **Relation expansion:** a matched `relation` belief pulls in its
  eligible participants.

## Program form

The bounty grades `main.py` (Python 3.13) once per case: it reads one
case from `/input/.in` (`{"events": [...], "request": {...}}`) and writes
a JSON array of at most 10 event ids to `/output/.out` (`[]` when nothing
supports the query). `main.py` is a small reader/writer around
`adapter.py`, the Sieve retrieval engine (written against memeval's
adapter protocol; the minimal `memeval_bridge` shim in `main.py` stands
in for the harness module, which the grading sandbox does not supply).
`adapter.py` itself is unchanged. See `manifest.json` for the original
harness manifest.

## Run it locally on one case

```bash
mkdir -p /tmp/case/input /tmp/case/output
cp <case>.json /tmp/case/input/.in
MAKEFUN_INPUT_DIR=/tmp/case/input MAKEFUN_OUTPUT_DIR=/tmp/case/output python3 main.py
cat /tmp/case/output/.out
```

## Status (honest version)

- The adapter passes its smoke test: `python3 tests/smoke_test.py` in
  the workspace (33/33, synthetic events only). The test files are not
  shipped in this repository.
- Fresh baseline scores measured 2026-11-30 on the public PMB suite:
  bm25 recall 0.9186 / nDCG 0.9206 / 48 of 76 passed; recent 11/76;
  null 15/76. On the bounty's hidden suite (30 cases, 100 points) the
  published baselines are null 27, recent 25, bm25 65.
- **Sieve v2 dev score (public 77 cases, official kit checker):
  75/77 passed** — 44/44 with-gold cases (mean recall 1.0, mean
  nDCG 0.9916), 31/33 empty-gold cases, mean precision 0.912, slowest
  case 0.072 s (cap 0.9 s). v1 scored 72/77 on the same suite. The
  two remaining failures are abstention cases whose false positives
  match more strongly than most gold ids, so no lexical rule can
  remove them without breaking gold. This is a dev score on public
  cases, not the hidden 30-case suite — do not convert it.
