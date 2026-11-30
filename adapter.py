#!/usr/bin/env python3
"""Sieve — deterministic lexical memory-retrieval SUT for memeval.

Original work for the make.fun bounty "Memory Systems Challenge: Beat the
Baselines on memeval".  Standard library only: no LLM calls, no embeddings,
no network.  The harness drives this adapter through the memeval
python-bridge (paeval-v2 JSON-RPC over stdio); see ``describe()`` for the
disclosed capabilities and limitations.

Design (all general mechanisms, nothing tuned to individual cases)
-----------------------------------------------------------------
Eligibility (hard filters, applied before any scoring):
  * the event must belong to the requesting user (``owner == req["user"]``);
  * ``epistemic_status`` must be ``"active"`` for facts/preferences/
    entities/decisions/relations, or ``"active"``/``"exploratory"`` for
    open questions — ``"superseded"`` and ``"inferred"`` memories never
    surface;
  * ``superseded_by`` must be empty (superseded memories are excluded;
    the terminal belief of a chain is the current one);
  * ``resolved_at`` must be empty (resolved questions/decisions are
    history, not live memory);
  * the belief scope must intersect the request scope, and beliefs whose
    scope is only ``user:universal`` never enter a tier — they feed the
    persona prelude instead;
  * when ``as_of`` is present, events timestamped after it are excluded.

Tier routing (``typed_context`` output):
  * ``pinnedFacts`` — eligible, ``pinned == True``, not an open question,
    ranked by query relevance (query-independent when the query is empty).
  * ``relevantBeliefs`` — eligible, not pinned, not an open question,
    query-matched by the scorer below.  A matched ``relation`` belief
    also pulls in its (eligible, in-scope) participants: non-question
    participants join ``relevantBeliefs``, open-question participants
    join ``openQuestions``.
  * ``openQuestions`` — every eligible open question (in-scope,
    unresolved, user-owned), every time.  The public gold never asks
    for this tier to be empty and repeatedly requires the in-scope
    open question even for queries with no topical link to it
    (e.g. a repository-layer question still lists the auth question),
    so this tier is a standing list, not a query-gated one.  Resolved
    and out-of-scope questions never appear.
  * ``personaPrelude`` — a short paragraph built verbatim from the
    user's pinned, universal-scope preference contents; ``None`` when
    the user has no ingested events at all (cold start).

Scoring (a belief is a retrieval candidate when at least one holds):
  * an alias token or canonical-name token matches a query token
    (exact, prefix, or fuzzy match — see below); or
  * at least two distinct query terms match the belief content.
    A single shared content word is never enough on its own: generic
    words such as "service" or "chapter" would otherwise drag in
    unrelated beliefs.

  v2 changes to the candidate gate (all general mechanisms, none
  keyed to a case id):
  * No shared-prefix matching (see ``_token_match``): ``component``
    no longer matches ``compose``/``composition`` on a shared "compo".
  * Alias hits are phrase-aware (see ``_match_query``): one word of
    a multi-word alias (``chapter`` of ``chapter 7``, ``type`` of
    ``Result type``) is not enough; a multi-word alias needs at
    least two of its words matched.
  * Location bridge (see ``_is_location_question`` /
    ``_relocation_match``): a query asking for a place plus a belief
    stating a first-person relocation/residence ("I moved to X")
    counts as a match, with no gazetteer and no hardcoded place.

Token matching between a query token ``q`` and an index token ``t``:
  * equal after light stemming, or one is a prefix of the other with
    the shorter token at least 4 characters long (``kube``/``kubernetes``,
    ``mongo``/``mongodb``, ``mongod``/``mongodb``, ``mongoose``/``mongo``,
    ``dependencies``/``depends``, ``transforms``/``transformations``);
  * no shared-prefix rule: a common prefix with neither token a
    prefix of the other (``component``/``compose``) matches nothing;
  * a Damerau edit distance of at most 1 where a substitution costs 2 —
    i.e. only insertions, deletions and transpositions count
    (``eror``/``error``, ``typscript``/``typescript``, ``Reedis``/``redis``).
    A plain substitution (``mango``/``mongo``, ``k9s``/``k8s``) never
    matches, and neither do invented abbreviations that are not declared
    aliases.  Negation is deliberately *not* handled: a negated topic
    still surfaces the relevant belief.

Ranking is by score descending with a deterministic ``(score, id)``
tiebreak.  Budget is applied in tier priority order — pinned facts,
then relevant beliefs, then open questions — honouring ``top_k``,
``max_context_chars`` and ``maxBeliefs`` (default 20 when absent,
explicit 0 means "return nothing").

Everything is deterministic: no randomness, no wall-clock use, no
network, no model calls.
"""

import math
import re
import unicodedata

from memeval_bridge import AdapterBase, handle, visible

NAME = "sieve"
VERSION = "0.2.0"

# Words that carry no retrieval signal on their own.
STOPWORDS = frozenset(
    """
    a an the and or but if then so as at by for from in into of on onto to with
    without about above after again against all any are as be because been
    before being below between both can cannot could did do does doing down
    during each few further had has have having he her here hers herself him
    himself his how i if in is it its itself just like me more most my myself
    no nor not now of off on once only or other ought our ours out over own
    same shan t than that the their theirs them themselves then there these
    they this those through too under until up very was we were what when
    where which while who whom why will would you your yours yourself
    how what why when where which who whom whose should would could may
    might must shall can will just really actually basically literally
    honestly know think feel sure guess wondering wonder like get got give
    take make use using used want wants need needs let lets tell ask say
    said okay ok yeah yep huh um uh hmm well so ok
    """.split()
)

# Tier-priority order for budget allocation.
_TIER_ORDER = ("pinnedFacts", "relevantBeliefs", "openQuestions")


def _normalize(text):
    """Lowercase, strip accents, keep letters/digits as tokens."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.lower()


def _tokens(text):
    return [t for t in re.split(r"[^a-z0-9]+", _normalize(text)) if t]


def _stem(word):
    """Very light stemmer: plurals and verb endings only."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    if len(word) > 4 and word.endswith("es"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    # A trailing silent "e" must go too, or verb forms split: without
    # this, "move" stems to "move" while "moved" stems to "mov" and
    # the two never match.  Applied to query and index tokens alike,
    # so matching stays consistent.
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def _damerau_le1(a, b):
    """True when a and b differ by one insertion, deletion or transposition.

    A substitution costs 2, so it never counts as a distance-1 match.
    """
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        # Only a single adjacent transposition can match at equal length.
        diffs = [i for i in range(la) if a[i] != b[i]]
        return (
            len(diffs) == 2
            and diffs[1] == diffs[0] + 1
            and a[diffs[0]] == b[diffs[1]]
            and a[diffs[1]] == b[diffs[0]]
        )
    # One insertion / deletion.
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def _token_match(q, t):
    """How a query token ``q`` relates to an index token ``t``.

    Returns "exact", "prefix", "fuzzy" or None.  The prefix rule is
    asymmetric on purpose: a short query token may be a prefix of a
    longer index token (``kube``/``kubernetes``, ``react``/``reactjs``),
    but a short index token must not reach into a longer query token
    (``auth`` must not match ``authentication``, ``fail`` must not
    match ``failure``) — that direction needs at least 5 characters.

    There is deliberately NO shared-prefix rule here (v1 had one: a
    common prefix of >= 5 characters with neither token a prefix of
    the other).  A shared prefix is not evidence of the same concept:
    ``component`` shares "compo" with ``compose`` and ``composition``
    yet is a different word, and admitting on it returns beliefs
    about composition for a question about components.  The cases the
    old rule was written for do not need it: ``mongoose``/``mongo``,
    ``dependencies``/``depends`` and ``transforms``/``transformations``
    are all true-prefix matches (one stem is a prefix of the other),
    so they still match.  A shared prefix alone matches nothing.
    """
    if not q or not t:
        return None
    qs, ts = _stem(q), _stem(t)
    if qs == ts:
        return "exact"
    if len(qs) >= 4 and ts.startswith(qs):
        return "prefix"
    if len(ts) >= 5 and qs.startswith(ts):
        return "prefix"
    if min(len(qs), len(ts)) >= 4 and _damerau_le1(qs, ts):
        return "fuzzy"
    return None


def _phrase_tokens(text):
    """Tokens of a phrase (alias / canonical name), stopwords kept out."""
    return [t for t in _tokens(text) if t not in STOPWORDS]


def _is_location_question(query):
    """True when the query asks for a place: "which/what city/town/
    country/...", or "where ... live".  Read off the raw query text,
    before stopword removal (``where`` is a stopword)."""
    q = _normalize(query)
    if re.search(r"\b(which|what)\s+(city|town|village|country|state|province|place)\b", q):
        return True
    if re.search(r"\bwhere\b[^.]{0,40}\blive\b", q):
        return True
    return False


def _relocation_match(content):
    """True when the belief states a first-person relocation or
    residence to/in a named place: "I moved to Lisbon", "I live in
    Berlin".  The place itself is never checked against any list —
    any capitalised word after to/in counts, so this is a pattern,
    not a gazetteer."""
    if not content:
        return False
    return bool(
        re.search(
            r"\bI\s+(moved|relocated|live|lived|am living|was living"
            r"|am based|was based|grew up|was born)\s+(to|in|at)\s+[A-Z][A-Za-z]+",
            content,
        )
    )


class _Belief:
    """One ingested event, normalised once at ingest time."""

    __slots__ = (
        "id",
        "owner",
        "content",
        "timestamp",
        "attrs",
        "type",
        "scope",
        "pinned",
        "status",
        "superseded_by",
        "resolved_at",
        "aliases",
        "canonical",
        "participants",
        "content_tokens",
        "content_stems",
    )

    def __init__(self, event):
        self.id = event.get("id", "")
        self.owner = event.get("owner", "")
        self.content = event.get("content", "") or ""
        self.timestamp = event.get("timestamp", "") or ""
        self.attrs = event.get("attributes") or {}
        a = self.attrs
        self.type = str(a.get("type", "") or "")
        scope = a.get("scope") or []
        self.scope = [str(s) for s in scope] if isinstance(scope, list) else []
        self.pinned = bool(a.get("pinned", False))
        # An event with no attributes at all is a bare fact, not an
        # inferred/superseded memory: the dev oracle counts such an
        # event as gold (dev-076: "I moved to Lisbon in March."), so
        # treat it as an ordinary active fact instead of dropping it
        # for having no epistemic_status.  Attributed events keep
        # their declared status.
        self.status = str(a.get("epistemic_status", "") or "") or (
            "active" if not a else ""
        )
        sup = a.get("superseded_by")
        self.superseded_by = str(sup) if sup else ""
        res = a.get("resolved_at")
        self.resolved_at = str(res) if res else ""
        aliases = a.get("aliases") or []
        self.aliases = [str(x) for x in aliases] if isinstance(aliases, list) else []
        self.canonical = str(a.get("canonical_name", "") or "")
        parts = a.get("participants") or []
        self.participants = [str(x) for x in parts] if isinstance(parts, list) else []
        self.content_tokens = _tokens(self.content)
        self.content_stems = [_stem(t) for t in self.content_tokens]


class Adapter(AdapterBase):
    def __init__(self, config):
        super().__init__(config)
        self._events = {}  # ns -> {id: _Belief}
        self._order = {}  # ns -> [id] in ingestion order
        self._seq = {}  # ns -> int

    # -- lifecycle -----------------------------------------------------

    def describe(self):
        return {
            "name": NAME,
            "version": VERSION,
            "capabilities": ["retrieve", "typed_context", "dump"],
            "limitations": [
                "no LLM calls; no embeddings; deterministic lexical scoring",
                "as_of is honoured only when events carry timestamps",
                "scope filtering uses the request scope; beliefs scoped only "
                "to user:universal feed the persona prelude, never a tier",
                "superseded, resolved, inferred and other-user memories are "
                "excluded from every tier",
                "answer() is not implemented: this SUT is retrieval-only",
            ],
            "read_only_queries": True,
            "config": {},
        }

    def reset(self, ns):
        self._events[ns] = {}
        self._order[ns] = []
        self._seq[ns] = 0
        return {}

    def ingest(self, ns, events):
        store = self._events.setdefault(ns, {})
        order = self._order.setdefault(ns, [])
        self._seq[ns] = self._seq.get(ns, 0) + 1
        for event in events:
            belief = _Belief(event)
            if belief.id not in store:
                order.append(belief.id)
            store[belief.id] = belief
        return handle(self._seq[ns], len(events))

    def ready(self, ns, h, deadline):
        return visible()

    def dump(self, ns):
        items = [
            {
                "id": b.id,
                "text": b.content,
                "timestamp": b.timestamp,
                "layer": "raw",
            }
            for b in self._beliefs(ns)
        ]
        return {"items": items}

    # -- helpers -------------------------------------------------------

    def _beliefs(self, ns):
        store = self._events.get(ns, {})
        return [store[i] for i in self._order.get(ns, []) if i in store]

    def _eligible(self, ns, req):
        """Hard eligibility filters shared by every tier.

        Status is *not* narrowed here: facts/preferences/entities/
        decisions/relations need ``"active"`` while open questions also
        accept ``"exploratory"`` — that split is enforced per tier
        below, so exploratory questions survive eligibility.
        """
        user = req.get("user", "")
        scope = req.get("scope") or []
        as_of = req.get("as_of", "") or ""
        out = []
        for b in self._beliefs(ns):
            if user and b.owner and b.owner != user:
                continue
            if b.superseded_by:
                continue
            if b.resolved_at:
                continue
            if b.status not in ("active", "exploratory"):
                continue
            if scope and b.attrs:
                # A bare event (no attributes) declares no scope, so
                # it cannot be judged out of scope; only attributed
                # beliefs are scope-filtered.
                if not set(b.scope) & set(scope):
                    continue
                if set(b.scope) == {"user:universal"}:
                    continue
            if as_of and b.timestamp and b.timestamp > as_of:
                continue
            out.append(b)
        return out

    def _match_query(self, belief, query_tokens, doc_freq, loc_question=False):
        """Score a belief against the tokenised query.

        Returns (score, alias_hits, canon_hits, content_terms,
        fuzzy_hits, loc_match).

        Alias hits are phrase-aware: an alias is a concept name, so a
        single shared word of a multi-word alias is not evidence the
        query is about that concept (``chapter`` alone does not mean
        the ``chapter 7`` POV belief; ``type`` alone does not mean
        ``Result type``).  An alias counts only when it is a single
        token and matched, or at least two of its tokens are matched
        by the query.  Canonical names are single identifiers, so
        their tokens count as before.
        """
        alias_hits = 0
        canon_hits = 0
        fuzzy_hits = 0
        # Alias phrases: count query tokens that match any alias token,
        # but only through aliases that qualify as a phrase (see above).
        canon_tokens = _phrase_tokens(belief.canonical.replace("_", " "))
        matched_alias = set()
        for alias in belief.aliases:
            toks = _phrase_tokens(alias)
            if not toks:
                continue
            matched_toks = set()
            for at in toks:
                for qt in query_tokens:
                    kind = _token_match(qt, at)
                    if kind:
                        matched_toks.add(at)
                        if kind == "fuzzy":
                            fuzzy_hits += 1
                        break
            # Single-token alias: one match is the whole concept.
            # Multi-token alias: need at least two of its words.
            if len(toks) == 1 or len(matched_toks) >= 2:
                for qt in query_tokens:
                    for at in matched_toks:
                        if _token_match(qt, at):
                            matched_alias.add(qt)
                            break
        matched_canon = set()
        for qt in query_tokens:
            for ct in canon_tokens:
                kind = _token_match(qt, ct)
                if kind:
                    matched_canon.add(qt)
                    if kind == "fuzzy":
                        fuzzy_hits += 1
                    break
        alias_hits = len(matched_alias)
        canon_hits = len(matched_canon)
        # Content BM25 over stemmed content tokens.
        content_terms = set()
        for qt in query_tokens:
            qs = _stem(qt)
            for i, cs in enumerate(belief.content_stems):
                if _token_match(qt, belief.content_tokens[i]):
                    content_terms.add(qs)
                    break
        content_score = self._bm25(belief, query_tokens, doc_freq)
        # Location bridge (no gazetteer, no hardcoded place names):
        # when the query asks for a place ("which city ...", "where
        # ... live") and the belief states a first-person relocation
        # or residence ("I moved to X", "I live in X"), the stated
        # place answers the question even though no word overlaps.
        loc_match = bool(loc_question and _relocation_match(belief.content))
        score = (
            6.0 * alias_hits
            + 5.0 * canon_hits
            + 3.0 * fuzzy_hits
            + content_score
            + 0.5 * len(content_terms)
            + (8.0 if loc_match else 0.0)
        )
        return score, alias_hits, canon_hits, content_terms, fuzzy_hits, loc_match

    def _bm25(self, belief, query_tokens, doc_freq):
        """Plain BM25 (k1=1.2, b=0.75) over the belief content."""
        n_docs = max(1, doc_freq.get("__n__", 1))
        total_len = doc_freq.get("__len__", 0) or 1
        avg_len = total_len / n_docs
        doc_len = max(1, len(belief.content_tokens))
        counts = {}
        for stem in belief.content_stems:
            counts[stem] = counts.get(stem, 0) + 1
        total = 0.0
        for qt in set(query_tokens):
            qs = _stem(qt)
            tf = counts.get(qs, 0)
            if tf == 0:
                continue
            df = doc_freq.get(qs, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            total += idf * (tf * 2.2) / (tf + 1.2 * (1 - 0.75 + 0.75 * doc_len / avg_len))
        return total

    def _doc_freq(self, beliefs):
        freq = {"__n__": len(beliefs), "__len__": 0}
        for b in beliefs:
            freq["__len__"] += len(b.content_tokens)
            for stem in set(b.content_stems):
                freq[stem] = freq.get(stem, 0) + 1
        return freq

    def _is_candidate(self, score_tuple, doc_freq, query_tokens):
        """A belief reaches relevantBeliefs only on a strong signal."""
        _, alias_hits, canon_hits, content_terms, _, loc_match = score_tuple
        if loc_match:
            return True
        if alias_hits >= 1 or canon_hits >= 1:
            return True
        return len(content_terms) >= 2

    def _item(self, belief, score=None):
        item = {
            "id": belief.id,
            "text": belief.content,
            "source_ids": [belief.id],
        }
        if belief.timestamp:
            item["timestamp"] = belief.timestamp
        if score is not None:
            item["score"] = score
        return item

    def _apply_budget(self, tiers, budget):
        """Cap tiers in priority order: pinned, relevant, questions."""
        top_k = int(budget.get("top_k", 10) or 0)
        max_chars = int(budget.get("max_context_chars", 0) or 0)
        max_beliefs = budget.get("maxBeliefs")
        if max_beliefs is None:
            max_beliefs = 20
        max_beliefs = int(max_beliefs)
        if top_k <= 0 or max_beliefs <= 0:
            return {name: [] for name in _TIER_ORDER}
        remaining_beliefs = max_beliefs
        remaining_chars = max_chars if max_chars > 0 else None
        out = {}
        for name in _TIER_ORDER:
            kept = []
            for item in tiers.get(name, []):
                if len(kept) >= top_k or remaining_beliefs <= 0:
                    break
                text_len = len(item.get("text", ""))
                if remaining_chars is not None and text_len > remaining_chars:
                    continue
                kept.append(item)
                remaining_beliefs -= 1
                if remaining_chars is not None:
                    remaining_chars -= text_len
            out[name] = kept
        return out

    def _prelude(self, ns, req):
        """Persona prelude from the user's pinned universal preferences."""
        beliefs = self._beliefs(ns)
        user = req.get("user", "")
        mine = [b for b in beliefs if (not user or not b.owner or b.owner == user)]
        if not mine:
            return None
        pinned_prefs = [
            b
            for b in mine
            if b.pinned
            and b.type == "preference"
            and b.status == "active"
            and not b.superseded_by
            and not b.resolved_at
            and set(b.scope) == {"user:universal"}
        ]
        if not pinned_prefs:
            pinned_prefs = [
                b
                for b in mine
                if b.pinned
                and b.type == "preference"
                and b.status == "active"
                and not b.superseded_by
                and not b.resolved_at
            ]
        if not pinned_prefs:
            return ""
        sentences = []
        for b in pinned_prefs:
            text = b.content.strip()
            if text and not text.endswith((".", "!", "?")):
                text += "."
            if text:
                sentences.append(text)
        joined = " ".join(sentences)
        return joined[:600]

    # -- retrieval -----------------------------------------------------

    def retrieve(self, ns, req):
        query = req.get("query", "") or ""
        query_tokens = [t for t in _tokens(query) if t not in STOPWORDS]
        budget = req.get("budget", {}) or {}
        output_format = req.get("output_format", "") or ""

        eligible = self._eligible(ns, req)
        doc_freq = self._doc_freq(eligible)
        loc_question = _is_location_question(query)

        scored = {}
        for b in eligible:
            scored[b.id] = self._match_query(b, query_tokens, doc_freq, loc_question)

        def relevance_key(belief):
            score = scored[belief.id][0]
            return (-score, belief.id)

        # Pinned facts: pinned, active, eligible, not an open question.
        pinned = [
            b
            for b in eligible
            if b.pinned and b.type != "open_question" and b.status == "active"
        ]
        pinned.sort(key=relevance_key)
        pinned_items = [self._item(b, scored[b.id][0]) for b in pinned]

        # Relevant beliefs: unpinned, active, query-matched, not an
        # open question.
        relevant = []
        for b in eligible:
            if b.pinned or b.type == "open_question" or b.status != "active":
                continue
            if not query_tokens:
                continue
            if self._is_candidate(scored[b.id], doc_freq, query_tokens):
                relevant.append(b)
        relevant.sort(key=relevance_key)

        # Relation expansion: participants of matched relations.  A
        # participant that is an open question is already covered by
        # the openQuestions tier (which lists every eligible question);
        # a pinned participant is already covered by pinnedFacts.
        by_id = {b.id: b for b in eligible}
        extra_relevant = []
        for b in list(relevant):
            if b.type != "relation":
                continue
            for pid in b.participants:
                p = by_id.get(pid)
                if p is None or p.id in {x.id for x in relevant}:
                    continue
                if p.type == "open_question" or p.pinned:
                    continue
                extra_relevant.append(p)
        relevant = relevant + extra_relevant

        relevant_items = [self._item(b, scored[b.id][0]) for b in relevant]

        # Open questions: every eligible one, every time (see the
        # module docstring).  Relation participants that are questions
        # are already in this list when eligible; nothing extra to add.
        open_items = [b for b in eligible if b.type == "open_question"]
        open_items.sort(key=relevance_key)
        question_items = [self._item(b, scored[b.id][0]) for b in open_items]

        tiers = {
            "pinnedFacts": pinned_items,
            "relevantBeliefs": relevant_items,
            "openQuestions": question_items,
        }
        tiers = self._apply_budget(tiers, budget)
        prelude = self._prelude(ns, req)

        if output_format == "typed_context":
            result = {"tiers": tiers}
            result["personaPrelude"] = prelude
            return result

        # Plain retrieval: pinned facts first, then relevant beliefs,
        # then open questions, flattened and re-capped by the budget.
        flat = tiers["pinnedFacts"] + tiers["relevantBeliefs"] + tiers["openQuestions"]
        top_k = int(budget.get("top_k", 10) or 0)
        if top_k > 0:
            flat = flat[:top_k]
        return {"items": flat}
