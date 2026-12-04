#!/usr/bin/env python3
"""Sieve v2 — program/v1 entrypoint for the make.fun memeval bounty.

The bounty replaces memeval's adapter protocol with one file in, one
file out (see the bounty rules): the program reads one case from
``/input/<id>.in`` and writes its answer to ``/output/<id>.out``. There
is no JSON-RPC adapter, no Docker and no host-side evaluator in the
grading sandbox. During a run ``/input`` holds exactly one file,
``<id>.in``; anything else the program writes is dropped.

NOTE (2026-12-04): v2 shipped with this wrong — it read a literal
``/input/.in`` and wrote a literal ``/output/.out``. The local dev
runner happens to use literal ``.in``/``.out`` names, so the bug was
invisible locally (75/77), but in the grading sandbox there is no file
called ``.in`` and every hidden case crashed with FileNotFoundError:
final score 0/100. The entrypoint below now takes the case id from the
one ``.in`` file actually present in ``/input`` and writes
``/output/<id>.out``; the literal ``.in`` layout is still accepted so
local dev testing keeps working.

Input (``.in``): one JSON object ``{"events": [...], "request": {...}}`` —
exactly what memeval's runner sends an adapter for one case (the events
of ``ingest``, then the payload of ``retrieve``).

Output (``.out``): one JSON array of event ids, ranked best first, at
most ``top_k`` (10) ids, no duplicates, every id an event of this case.
``[]`` when no event supports the query.

Which ids are output: the gold set for every case is memeval's
``relevantBeliefs`` tier only. Pinned facts, open questions, universal
preferences and superseded / out-of-scope beliefs are never gold, so
this entrypoint returns *only* the adapter's ``relevantBeliefs`` tier —
never the plain ``retrieval`` flattening (pinned + relevant + questions),
which would waste top-10 slots on ids that can never be gold. A small
safety filter re-checks each id against the published gold rule
(owner, active, not superseded, not resolved, not pinned, not an open
question, not universal-only scope, in the query's scope).

Budget: only ``top_k`` is enforced by the output rules, so only it is
honoured here. ``maxBeliefs`` / ``max_context_chars`` are given room
instead: in the adapter they cap tiers in priority order (pinned first),
so a small ``maxBeliefs`` could squeeze the relevant beliefs out of the
answer entirely. The bounty rules say the budget "is passed on as
memeval passes it, and nothing checks it", so the answer is capped at
``top_k`` below and nothing else.

The adapter (``adapter.py``) was written against the memeval harness,
which supplies a ``memeval_bridge`` module (``AdapterBase``, ``handle``,
``visible``) at evaluation time. The program/v1 sandbox has no harness,
so this file provides those three names itself as a minimal shim,
written from the adapter-protocol spec for this entry. It is original
code, not the harness module. ``adapter.py`` itself is unchanged.

Standard library only. No network, no model calls, fully deterministic:
the same case always writes the same bytes.
"""

import json
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# --- minimal memeval_bridge shim (see module docstring) -----------------
class _AdapterBase:
    """Stand-in for the harness-supplied AdapterBase."""

    def __init__(self, config):
        self.config = config

    def close(self):
        pass


def _handle(sequence, count):
    return {"batch_seq": sequence, "accepted": count, "filtered": 0, "failed": 0}


def _visible():
    return {"visible": True, "stages": [{"name": "memory", "status": "ok"}], "warnings": []}


_bridge = types.ModuleType("memeval_bridge")
_bridge.AdapterBase = _AdapterBase
_bridge.handle = _handle
_bridge.visible = _visible
sys.modules["memeval_bridge"] = _bridge

from adapter import Adapter  # noqa: E402


def _gold_eligible(event, user, scope):
    """Re-check one event against the published gold rule."""
    attrs = event.get("attributes") or {}
    if user and event.get("owner") and event.get("owner") != user:
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("resolved_at"):
        return False
    # A bare event (empty attributes) is an ordinary active fact: the
    # dev oracle counts one as gold (dev-076), so do not reject it for
    # having no epistemic_status or no scope.  Attributed events keep
    # the full checks below.
    status = str(attrs.get("epistemic_status", "") or "")
    if status not in ("active", "exploratory") and attrs:
        return False
    if attrs.get("pinned"):
        return False
    if str(attrs.get("type", "") or "") == "open_question":
        return False
    ev_scope = attrs.get("scope") or []
    if isinstance(ev_scope, list) and set(ev_scope) == {"user:universal"}:
        return False
    if scope and attrs and isinstance(ev_scope, list):
        if not (set(ev_scope) & set(scope)):
            return False
    return True


def _find_case_file(in_dir):
    """Return (case_id, path) for the one case file in ``in_dir``.

    The grading sandbox holds exactly one file, ``<id>.in`` (RULES.txt:
    "During a run, /input holds exactly one file, <id>.in. Your program
    must write /output/<id>.out"). The case id is the filename minus
    the ``.in`` suffix. A literal ``.in`` file — the layout the local
    dev runner uses — is still accepted (case_id None) so local testing
    keeps working.
    """
    try:
        names = sorted(os.listdir(in_dir))
    except FileNotFoundError:
        names = []
    for name in names:
        if name.endswith(".in") and name != ".in":
            return name[:-3], os.path.join(in_dir, name)
    return None, os.path.join(in_dir, ".in")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    case_id, in_path = _find_case_file(in_dir)
    with open(in_path, "r", encoding="utf-8") as f:
        case = json.load(f)

    events = case.get("events") or []
    request = case.get("request") or {}
    budget = dict(request.get("budget") or {})
    try:
        top_k = int(budget.get("top_k") or 10)
    except (TypeError, ValueError):
        top_k = 10
    if top_k <= 0:
        top_k = 10

    req = {
        "query": request.get("query", "") or "",
        "user": request.get("user", "") or "",
        "scope": request.get("scope") or [],
        "budget": {"top_k": top_k, "max_context_chars": 1000000, "maxBeliefs": 1000},
        "output_format": "typed_context",
    }
    if request.get("as_of"):
        req["as_of"] = request.get("as_of")

    adapter = Adapter({})
    adapter.reset("ns")
    adapter.ingest("ns", events)
    result = adapter.retrieve("ns", req)

    by_id = {e.get("id"): e for e in events}
    user = req["user"]
    scope = req["scope"]
    out = []
    seen = set()
    for item in result.get("tiers", {}).get("relevantBeliefs", []):
        eid = item.get("id")
        if not eid or eid in seen:
            continue
        event = by_id.get(eid)
        if event is None:
            continue
        if not _gold_eligible(event, user, scope):
            continue
        seen.add(eid)
        out.append(eid)
        if len(out) >= top_k:
            break

    os.makedirs(out_dir, exist_ok=True)
    out_name = (case_id + ".out") if case_id else ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
        f.write(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
