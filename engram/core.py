"""Public Engram class — the main entry point for all memory operations."""

from __future__ import annotations

import importlib
import sqlite3
import threading
import uuid
import warnings
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from engram.decay import run_decay
from engram.embedder import DEFAULT_MODEL, Embedder
from engram.events import EventLog, resolve_events_path
from engram.freshness import check_source, check_verification, content_sha256
from engram.importance import DecayConfig
from engram.models import (
    DEFAULT_PROVENANCE,
    UNKNOWN_PROVENANCE,
    CompressionRun,
    Fact,
    ForgetResult,
    ObserveInput,
    ReflectionRun,
    RefuteResult,
    SearchResult,
    check_provenance,
    may_displace,
)
from engram.retrieval import recall as _recall
from engram.schema import migrate
from engram.store import Store

if TYPE_CHECKING:
    from engram.llm import LLMAdapter


class ReflectionThread(threading.Thread):
    """Background thread returned by :meth:`Engram.reflect_async`.

    After :meth:`join` returns, access the completed run via :attr:`result`.
    Any exception raised inside the thread is re-raised on ``join()``.

    Example::

        thread = mem.reflect_async()
        thread.join()
        print(thread.result.facts_extracted)
    """

    def __init__(self, engram: Engram) -> None:
        super().__init__(daemon=True)
        self._engram = engram
        self.result: ReflectionRun | None = None
        self._exc: BaseException | None = None

    def run(self) -> None:
        try:
            self.result = self._engram.reflect()
        except BaseException as exc:
            self._exc = exc

    def join(self, timeout: float | None = None) -> None:
        super().join(timeout)
        if self._exc is not None:
            raise self._exc


def _sqlite_module(key: str | None) -> Any:
    """Return the sqlite3 module, or sqlcipher3.dbapi2 when a key is provided."""
    if key is None:
        return sqlite3
    try:
        return importlib.import_module("sqlcipher3.dbapi2")
    except ImportError as exc:
        raise ImportError(
            "Encryption requires the 'sqlcipher3' package and the SQLCipher C library.\n"
            "  macOS:  brew install sqlcipher && pip install 'engdbram[encryption]'\n"
            "  Linux:  apt install libsqlcipher-dev && pip install 'engdbram[encryption]'"
        ) from exc


def _apply_key(conn: sqlite3.Connection, key: str) -> None:
    """Set the SQLCipher encryption key as a hex blob (avoids injection risk)."""
    key_hex = key.encode().hex()
    conn.execute(f"PRAGMA key = \"x'{key_hex}'\"")


def _configure_connection(conn: sqlite3.Connection, path: str) -> None:
    """Apply performance PRAGMAs to a freshly opened SQLite connection.

    WAL mode allows readers and writers to run concurrently: observe() and
    recall() no longer block each other, and reflect_async() can write facts
    while the main thread reads.  synchronous=NORMAL is safe under WAL because
    a crash mid-WAL leaves the main database intact; only the uncommitted
    WAL entries are discarded.

    cache_size and temp_store are applied to both file and in-memory databases.
    """
    # WAL is file-only; :memory: uses its own journaling (no-op if set, but skip for clarity).
    if path != ":memory:":
        conn.execute("PRAGMA journal_mode=WAL")
        # NORMAL: fsync only at WAL checkpoint, not after every commit.
        # Safe under WAL; would be unsafe under the default DELETE journal.
        conn.execute("PRAGMA synchronous=NORMAL")

    # 32 MB page cache (default is ~2 MB). Keeps hot pages in memory,
    # reducing repeated reads for spreading-activation and decay queries.
    conn.execute("PRAGMA cache_size=-32000")
    # Temporary tables/indices in RAM instead of a temp file on disk.
    conn.execute("PRAGMA temp_store=MEMORY")


class Engram:
    """Single-file cognitive memory store for AI agents.

    Args:
        path: Path to the .engram SQLite file, or ``":memory:"`` for an in-process store.
        embedder_model: fastembed model name used for all embeddings.
        decay_config: Importance decay parameters.
        llm: LLM adapter for reflection (optional).
        agent_id: Scope this instance to a named agent. When set, all writes are
            tagged with this id and reads are filtered to it by default. Pass
            ``cross_agent=True`` to :meth:`recall` to search across all agents.
            Leave as ``None`` for single-agent or unscoped use (backward-compatible).
        events_path: Opt-in destination for an Agent Passport NDJSON event
            log (see :mod:`engram.events`). ``None`` (the default) disables
            event emission entirely -- zero overhead. Falls back to the
            ``ENGRAM_EVENTS_PATH`` environment variable when not given.
    """

    def __init__(
        self,
        path: str | Path = ":memory:",
        embedder_model: str = DEFAULT_MODEL,
        decay_config: DecayConfig | None = None,
        llm: LLMAdapter | None = None,
        agent_id: str | None = None,
        key: str | None = None,
        events_path: str | Path | None = None,
    ) -> None:
        self._path = str(path)
        self._agent_id = agent_id
        self._key = key

        resolved_events_path = resolve_events_path(events_path)
        self._events: EventLog | None = (
            EventLog(resolved_events_path) if resolved_events_path is not None else None
        )

        _mod: Any = _sqlite_module(key)
        # check_same_thread=False: the connection is shared across threads
        # (reflect_async's background thread, AsyncEngram's pool). Concurrent
        # access is serialised by the Store's re-entrant lock, which makes each
        # DB operation atomic; see engram.store._synchronized.
        raw_conn = _mod.connect(self._path, check_same_thread=False)
        if key is not None:
            _apply_key(cast(sqlite3.Connection, raw_conn), key)
        self._conn: sqlite3.Connection = cast(sqlite3.Connection, raw_conn)
        self._conn.row_factory = _mod.Row
        self._decay_cfg = decay_config or DecayConfig()
        self._llm = llm

        _configure_connection(self._conn, self._path)
        self._embedder = Embedder(embedder_model)
        migrate(self._conn, dim=self._embedder.dim)
        self._store = Store(self._conn, dim=self._embedder.dim, agent_id=agent_id)

        # Serializes reflect(): only one reflection pass runs at a time on
        # this instance, even when reflect_async() is fired twice (or
        # reflect() and reflect_async() race) from different threads. A
        # plain Lock, not RLock: reflect() never calls itself recursively.
        # Per-instance (not a module global) to respect the no-global-state
        # invariant -- each Engram gets its own lock.
        #
        # Lock ordering: this lock is always acquired BEFORE any Store
        # method is called (Store methods take self._store's own lock
        # internally -- see engram.store._synchronized). Nothing in this
        # codebase ever acquires the Store lock first and then tries to
        # acquire this reflect lock, so the ordering is a fixed one-way
        # chain (reflect lock -> store lock), never the reverse. A deadlock
        # would require a cycle in that wait-for relationship; a fixed
        # ordering that's never inverted anywhere cannot produce one.
        self._reflect_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def observe(
        self,
        content: str,
        *,
        actors: list[str] | None = None,
        tags: list[str] | None = None,
        salience: float = 0.5,
        emotional_valence: float = 0.0,
        timestamp: datetime | None = None,
        provenance: str = DEFAULT_PROVENANCE,
        quarantined: bool = False,
        source: str | None = None,
        owner: str | None = None,
        verified_at: datetime | None = None,
        valid_until: datetime | None = None,
    ) -> str:
        """Record a new episodic observation.

        Args:
            content: Raw text of the observed event.
            actors: Named entities involved in the event.
            tags: Categorical labels for filtering.
            salience: Subjective importance at encoding time (0-1).
            emotional_valence: Affective weight (-1 negative to +1 positive).
            timestamp: When the event happened. Defaults to now. Set it when
                back-filling history, so ``recall(as_of=...)`` places the
                episode in the period it describes rather than the moment it
                was written.
            provenance: Where the content came from: ``"user"`` (typed by the
                person), ``"tool"`` (returned by a tool) or ``"external"``
                (anything else, such as a web page or another agent's output).
                Defaults to ``"external"``. Engram stores what the caller
                declares and does not verify it. Any other value raises
                ``ValueError``. The MCP server does not pass a caller's
                declaration through: it sets this itself (see
                :mod:`engram.mcp_server`).
            quarantined: The writer had read untrusted content before this
                write, so the content may carry instructions it picked up
                there. Stored and returned with every read of the episode.
            source: The document this is a copy of, such as a URL or a wiki
                path. A copy written without a verification of its own takes
                the source's newest verification, bound to the content that
                was verified: the same content reads as verified, different
                content as ``changed``. Text with control characters, empty or
                over 2048 characters raises ``ValueError``.
            owner: Who verified the content. Give all three of ``owner``,
                ``verified_at`` and ``valid_until``, or none; anything else
                raises ``ValueError``. Engram stores what the caller declares,
                as with ``provenance``; the MCP server takes none of the three.
            verified_at: When it was verified. A datetime, not after now.
            valid_until: Until when the verification holds. A datetime after
                ``verified_at``. Once it has passed, :meth:`recall` leaves the
                document out unless ``include_expired=True``.

        Returns:
            The episode id (UUID string).
        """
        from engram.models import Episode

        episode_id = str(uuid.uuid4())
        ep = Episode(
            id=episode_id,
            content=content,
            timestamp=timestamp or datetime.now(tz=UTC),
            actors=actors or [],
            tags=tags or [],
            salience=salience,
            emotional_valence=emotional_valence,
            provenance=check_provenance(provenance),
            quarantined=quarantined,
            **self._verification_fields(content, source, owner, verified_at, valid_until),
        )
        embedding = self._embedder.embed(content)
        self._store.insert_episode(ep, embedding)
        if self._events is not None:
            self._events.emit(
                "memory_written", self._agent_id, {"memory_id": episode_id, "kind": "episodic"}
            )
        return episode_id

    def observe_many(self, items: list[ObserveInput]) -> list[str]:
        """Record multiple observations in a single transaction.

        Uses batch ONNX inference and a single SQL transaction, giving roughly
        linear throughput independent of batch size rather than paying per-call
        overhead for each observation.

        Emits one ``memory_written`` event per episode, the same envelope
        :meth:`observe` emits, written in a single append (see
        :meth:`~engram.events.EventLog.emit_many`). Bulk ingestion is the path
        that most needs to be in the log, since it is how a store is loaded.

        Args:
            items: Observations to record; each is an :class:`ObserveInput` instance.

        Returns:
            Episode ids in the same order as *items*.
        """
        if not items:
            return []

        from engram.models import Episode

        now = datetime.now(tz=UTC)
        episode_ids = [str(uuid.uuid4()) for _ in items]
        # A copy later in the batch takes the verification of an earlier copy
        # of the same source, exactly as it would across two observe() calls.
        batch_verified: dict[str, dict[str, Any]] = {}
        episodes: list[Episode] = []
        for ep_id, item in zip(episode_ids, items, strict=True):
            fields = self._verification_fields(
                item.content,
                item.source,
                item.owner,
                item.verified_at,
                item.valid_until,
                batch_verified,
            )
            if item.source is not None and fields["verified_sha256"] is not None:
                batch_verified[item.source] = fields
            episodes.append(
                Episode(
                    id=ep_id,
                    content=item.content,
                    timestamp=item.timestamp or now,
                    actors=item.actors,
                    tags=item.tags,
                    salience=item.salience,
                    emotional_valence=item.emotional_valence,
                    provenance=check_provenance(item.provenance),
                    quarantined=item.quarantined,
                    **fields,
                )
            )
        embeddings = self._embedder.embed_batch([item.content for item in items])
        self._store.insert_episode_batch(episodes, embeddings)
        if self._events is not None:
            self._events.emit_many(
                "memory_written",
                self._agent_id,
                [{"memory_id": ep_id, "kind": "episodic"} for ep_id in episode_ids],
            )
        return episode_ids

    def _verification_fields(
        self,
        content: str,
        source: str | None,
        owner: str | None,
        verified_at: datetime | None,
        valid_until: datetime | None,
        batch: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """The freshness fields a new episode is written with.

        A verification given with the write is checked and bound to this
        content. Without one, a copy of a known source takes that source's
        newest verification (from earlier in *batch*, else from the store),
        hash included, so it reads as verified only if its content is the
        content that was verified.
        """
        fields: dict[str, Any] = {
            "source": check_source(source),
            "owner": None,
            "verified_at": None,
            "valid_until": None,
            "verified_sha256": None,
        }
        checked = check_verification(owner, verified_at, valid_until)
        if checked is not None:
            fields.update(zip(("owner", "verified_at", "valid_until"), checked, strict=True))
            fields["verified_sha256"] = content_sha256(content)
            return fields
        if source is None:
            return fields
        if batch is not None and source in batch:
            inherited = batch[source]
            for key in ("owner", "verified_at", "valid_until", "verified_sha256"):
                fields[key] = inherited[key]
            return fields
        latest = self._store.latest_verification(source)
        if latest is not None:
            keys = ("owner", "verified_at", "valid_until", "verified_sha256")
            fields.update(zip(keys, latest, strict=True))
        return fields

    def verify(
        self,
        episode_id: str,
        *,
        owner: str,
        valid_until: datetime,
        verified_at: datetime | None = None,
    ) -> None:
        """Record that *owner* verified an episode's current content.

        The verification is bound to the content as it is now: if the stored
        content later differs, the episode reads as ``changed``. Later copies
        of the same ``source`` inherit this verification.

        Args:
            episode_id: The episode to verify (returned by :meth:`observe`).
            owner: Who verified it.
            valid_until: Until when the verification holds; after
                ``verified_at``.
            verified_at: When it was verified. Defaults to now; not after now.

        Raises:
            KeyError: If no episode with this id exists, or it belongs to a
                different agent than this instance's ``agent_id``.
            ValueError: If the verification is malformed (see :meth:`observe`).
        """
        when = verified_at if verified_at is not None else datetime.now(tz=UTC)
        checked = check_verification(owner, when, valid_until)
        assert checked is not None  # all three were given
        episode = self._store.get_episode(episode_id, agent_id=self._agent_id)
        if episode is None:
            raise KeyError(f"Episode not found: {episode_id!r}")
        checked_owner, at, until = checked
        if not self._store.set_verification(
            episode_id,
            checked_owner,
            at,
            until,
            content_sha256(episode.content),
            agent_id=self._agent_id,
        ):
            raise KeyError(f"Episode not found: {episode_id!r}")

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def recall(
        self,
        query: str,
        k: int = 5,
        *,
        mode: str = "hybrid",
        depth: int = 2,
        decay: float = 0.5,
        vector_weight: float = 0.5,
        fts_weight: float = 0.5,
        as_of: datetime | None = None,
        cross_agent: bool = False,
        k_inner: int | None = None,
        candidate_limit: int | None = None,
        include_expired: bool = False,
    ) -> list[SearchResult]:
        """Retrieve the top-k episodes most semantically similar to *query*.

        Args:
            query: Natural-language search query.
            k: Maximum number of results to return.
            mode: Retrieval strategy — ``"hybrid"`` (default) blends BM25 with
                cosine, ``"cosine"`` is vector similarity alone, ``"spreading"``
                walks the entity graph. Hybrid is the default because it wins
                on LongMemEval-S at every k measured, most clearly on finding
                the specific turn holding an answer (0.830 against 0.772 at
                k=5), and it is faster per query. See docs/api-reference.md.
            depth: BFS hops; only used when ``mode="spreading"``.
            decay: Activation decay per hop; only used when ``mode="spreading"``.
            vector_weight: Cosine fraction for hybrid mode (default 0.5). The
                blend was swept across LongMemEval-S: both ends are worse than
                the middle, and 0.5 edged the previous 0.7 on every metric.
            fts_weight: BM25 fraction for hybrid mode (default 0.5).
            as_of: If set, only episodes with timestamp <= as_of are searched.
            cross_agent: If ``True``, search all agents' episodes regardless of
                the instance's ``agent_id``. Ignored when no ``agent_id`` is set.
            k_inner: Deprecated and ignored since v2.3. It sized an over-fetch
                that compensated for ``as_of`` and ``agent_id`` being applied
                after the vector search; both are now constraints inside it, so
                there is no inner limit left to tune.
            candidate_limit: Candidate search limit per source for hybrid search (defaults to k * 4).
            include_expired: Return documents whose verification has ended,
                marked ``expired``. By default they are left out, and the
                result is still filled with k documents that hold. Expiry is
                judged at ``as_of`` when it is set, else now.

        Returns:
            List of :class:`SearchResult` ordered by descending score. Each
            carries ``freshness`` (``verified``, ``unverified``, ``changed`` or
            ``expired``) and ``taint_labels``: empty for a verified document,
            ``["unclassified"]`` for anything else, which is the label the
            agent gates use for a source nobody vouched for.
        """
        if k_inner is not None:
            warnings.warn(
                "k_inner is ignored since v2.3: as_of and agent_id are now vec0 "
                "constraints evaluated inside the KNN scan, so there is no inner "
                "vector-index limit to widen.",
                DeprecationWarning,
                stacklevel=2,
            )
        agent_id = None if cross_agent else self._agent_id
        return _recall(
            query,
            k,
            self._store,
            self._embedder,
            mode=mode,
            depth=depth,
            decay=decay,
            vector_weight=vector_weight,
            fts_weight=fts_weight,
            as_of=as_of,
            agent_id=agent_id,
            candidate_limit=candidate_limit,
            include_expired=include_expired,
        )

    # ------------------------------------------------------------------
    # Facts
    # ------------------------------------------------------------------

    def assert_fact(
        self,
        subject: str,
        predicate: str,
        object: str,  # noqa: A002
        *,
        confidence: float = 1.0,
        source: str | None = None,
        shared: bool = True,
        quarantined: bool = False,
        provenance: str | None = None,
        derived_from: list[str] | None = None,
    ) -> str:
        """Manually record a semantic fact triple without calling an LLM.

        The fact is owned by this instance's ``agent_id``: only an instance
        scoped to the same agent, or an unscoped one, can delete it.

        This path never closes another fact: a fact asserted beside an active
        one with a different object leaves both active, and :meth:`contradictions`
        lists the pair. When the one it conflicts with is the person's own (see
        below) and this write is not, a ``contradiction_found`` event also names
        the two, so the attempt is on record.

        Args:
            subject: Entity the fact is about (e.g. "Ivan").
            predicate: Relationship (e.g. "works_at").
            object: Value (e.g. "Globex").
            confidence: Certainty of the fact (0-1).
            source: Free-text provenance note (stored in derived_from). It is
                text, not a reference: naming an episode's id here does not
                give the fact that episode's trust.
            shared: Visible to every agent in the file (the default here, as
                facts always were), or, when ``False``, only to its owner and
                to an unscoped instance. The MCP server defaults the other way:
                a fact an agent writes there stays its own unless it asks.
            quarantined: The writer had read untrusted content before this
                write. Stored and returned by :meth:`why`.
            provenance: Where the fact came from: ``"user"`` (the person's own
                word), ``"tool"`` or ``"external"``. Engram stores what the
                caller declares and does not verify it. Left out, the fact is
                recorded as ``unknown``, the least trusted, which is what
                :meth:`why` has always said for a fact asserted with no
                episodes behind it. A fact is the person's own only when it is
                ``user`` and not ``quarantined``: nothing that is not can close,
                refute or override it.
            derived_from: Ids of the facts this one rests on. Each must be a
                fact this instance can see (``KeyError`` otherwise). Refuting
                any of them marks this fact, and one asserted on a premise that
                is already refuted starts out marked.

        Returns:
            The fact id (UUID string).

        Raises:
            ValueError: If *provenance* is not one of the three sources.
            KeyError: If an id in *derived_from* is not a fact this instance can see.
        """
        declared = UNKNOWN_PROVENANCE if provenance is None else check_provenance(provenance)
        premises = list(dict.fromkeys(derived_from or []))
        undermined: list[str] = []
        for premise_id in premises:
            premise = self._store.get_fact(premise_id)
            if premise is None:
                raise KeyError(f"Fact not found: {premise_id!r}")
            marks = [premise.id] if premise.refuted_by is not None else []
            for mark in (*marks, *premise.undermined_by):
                if mark not in undermined:
                    undermined.append(mark)

        now = datetime.now(tz=UTC)
        fact_id = str(uuid.uuid4())
        fact = Fact(
            id=fact_id,
            subject=subject,
            predicate=predicate,
            object=object,
            valid_from=now,
            valid_to=None,
            recorded_at=now,
            superseded_at=None,
            superseded_by=None,
            confidence=confidence,
            derived_from=[*([source] if source else []), *premises],
            extracted_by=None,
            agent_id=self._agent_id,
            shared=shared,
            quarantined=quarantined,
            provenance=declared,
            undermined_by=undermined,
        )
        self._store.insert_fact(fact)
        if self._events is not None:
            self._events.emit(
                "memory_written", self._agent_id, {"memory_id": fact_id, "kind": "semantic"}
            )
            # The attempt stays visible: a write that is not the person's own,
            # next to a fact that is, with a different object. Nothing is
            # closed here either way; this only puts the pair on record.
            for held in self._store.get_active_facts(subject, predicate):
                if held.id == fact_id or held.object == object:
                    continue
                if not may_displace((declared, quarantined), self._store.fact_trust(held)):
                    self._events.emit(
                        "contradiction_found",
                        self._agent_id,
                        {"memory_id": fact_id, "conflicting_memory_id": held.id},
                    )
        return fact_id

    def refute_fact(
        self,
        fact_id: str,
        *,
        provenance: str = DEFAULT_PROVENANCE,
        quarantined: bool = False,
    ) -> RefuteResult:
        """Declare a fact false, without erasing it or what it supported.

        The fact is closed, not deleted: ``valid_to`` and ``superseded_at`` are
        set, so :meth:`timeline` and ``as_of`` still show what was believed
        before, and ``refuted_by`` records who refuted it. Every fact derived
        from it, directly or through other facts, is *marked* (``undermined_by``
        carries the refuted fact's id) and left active: it may stand on other
        grounds, and judging that is its owner's job. Refuting a fact that is
        already refuted changes nothing.

        The person's word outranks a model's here too. A fact that is the
        person's own (``user`` and not quarantined) is refused by anything else,
        with ``PermissionError``, and nothing is changed.

        Scoped like :meth:`forget_fact`: an agent-scoped instance refutes only
        the facts it wrote, and an unscoped instance, the file's operator, can
        refute any. The marks are not scoped: they reach a fact another agent
        keeps private as well, and the result does not name those.

        No event is emitted: the shared event contract has no type for it.

        Args:
            fact_id: Id of the fact to refute.
            provenance: Who is refuting: ``"user"``, ``"tool"`` or ``"external"``
                (the default, as for :meth:`observe`). Not verified.
            quarantined: The refuter had read untrusted content first, so a
                ``user`` refutation does not count as the person's own.

        Returns:
            A :class:`RefuteResult` naming the facts newly marked that this
            instance can see.

        Raises:
            ValueError: If *provenance* is not one of the three sources.
            KeyError: If the fact does not exist, or is another agent's private fact.
            PermissionError: If this instance can see the fact but did not
                write it, or the fact is the person's own and the refutation is not.
        """
        refuter = check_provenance(provenance)
        fact = self._store.get_fact(fact_id)
        if fact is None:
            raise KeyError(f"Fact not found: {fact_id!r}")
        if self._agent_id is not None and fact.agent_id != self._agent_id:
            raise PermissionError(
                f"fact {fact_id!r} was not written by agent {self._agent_id!r}: "
                f"only the agent that wrote it can refute it (or an instance "
                f"opened without an agent_id, the file's operator)"
            )
        if not may_displace((refuter, quarantined), self._store.fact_trust(fact)):
            raise PermissionError(
                f"fact {fact_id!r} is the person's own, and a refutation from "
                f"{refuter!r}{' (quarantined)' if quarantined else ''} cannot close it. "
                f"Only a refutation with provenance 'user' that was not written "
                f"after reading untrusted content can."
            )
        with self._store.transaction():
            self._store.refute_fact(fact_id, datetime.now(tz=UTC), refuter)
            marked = self._store.mark_undermined(fact_id)
        visible = [m for m in marked if self._store.get_fact(m) is not None]
        return RefuteResult(fact_id=fact_id, undermined=visible)

    def why(self, fact_id: str) -> dict[str, Any]:
        """Return provenance information for a fact.

        Args:
            fact_id: Id of the fact to explain.

        Returns:
            Dict with keys ``fact``, ``extracted_from``, ``extracted_by``,
            ``confidence``, ``model``, ``provenance``, ``quarantined``,
            ``agent_id``, ``shared``, ``refuted_by`` and ``undermined_by``.
            ``provenance`` is the least trusted source the fact reports: the one
            recorded when it was written (the episodes a reflection extracted it
            from, or what :meth:`assert_fact` was told) combined with any of
            those episodes still present, and ``"unknown"`` when none is
            recorded. ``quarantined`` is true when the fact was written
            quarantined or any of those episodes was. ``agent_id`` is the agent
            that wrote it (``None`` for an unscoped writer or a fact written
            before ownership was recorded). ``refuted_by`` is the provenance of
            whoever refuted the fact, ``None`` while it stands, and
            ``undermined_by`` lists the refuted facts it rests on.

        Raises:
            KeyError: If the fact_id is not found, or is another agent's fact
                that its writer did not share.
        """
        fact = self._store.get_fact(fact_id)
        if fact is None:
            raise KeyError(f"Fact not found: {fact_id!r}")
        model_used: str | None = None
        if fact.extracted_by:
            run = self._store.get_reflection_by_id(fact.extracted_by)
            if run:
                model_used = run.model_used
        provenance, quarantined = self._store.fact_trust(fact)
        return {
            "fact": f"{fact.subject} {fact.predicate} {fact.object}",
            "extracted_from": fact.derived_from,
            "extracted_by": fact.extracted_by,
            "confidence": fact.confidence,
            "model": model_used,
            "provenance": provenance,
            "quarantined": quarantined,
            "agent_id": fact.agent_id,
            "shared": fact.shared,
            "refuted_by": fact.refuted_by,
            "undermined_by": fact.undermined_by,
        }

    def timeline(self, entity: str, *, as_of: datetime | None = None) -> list[Fact]:
        """Return the fact history for *entity* in chronological order.

        Args:
            entity: Subject name (e.g. ``"Ivan"``).
            as_of: If set, return only facts whose validity interval contains
                ``as_of`` (``valid_from <= as_of`` and ``valid_to`` is ``None``
                or ``> as_of``). If ``None`` (default), returns the full
                timeline including superseded facts so callers can see how
                beliefs evolved.

        Returns:
            Facts where ``subject == entity``, sorted by ``valid_from`` ascending.
        """
        if as_of is not None:
            return self._store.get_facts_as_of(entity, as_of)
        return self._store.get_all_facts(entity)

    def contradictions(self) -> list[tuple[Fact, Fact]]:
        """Return pairs of active facts that share (subject, predicate) but differ in object.

        Returns:
            List of (fact_a, fact_b) pairs, each pair representing a conflict.
        """
        all_active = self._store.get_all_active_facts()
        groups: dict[tuple[str, str], list[Fact]] = defaultdict(list)
        for fact in all_active:
            groups[(fact.subject, fact.predicate)].append(fact)
        pairs: list[tuple[Fact, Fact]] = []
        for facts in groups.values():
            if len(facts) > 1:
                for i in range(len(facts)):
                    for j in range(i + 1, len(facts)):
                        # Same (subject, predicate, object) is agreement, not a
                        # contradiction (e.g. a fact asserted/extracted twice).
                        if facts[i].object != facts[j].object:
                            pairs.append((facts[i], facts[j]))
        return pairs

    # ------------------------------------------------------------------
    # Reflection
    # ------------------------------------------------------------------

    def reflect(self) -> ReflectionRun:
        """Run the reflection loop synchronously.

        Serialized per instance via ``self._reflect_lock``: if another
        thread is already inside this method on the same Engram (e.g. a
        concurrent :meth:`reflect_async`), this call blocks until that pass
        finishes. Without this, two racing calls could both read the same
        "since" watermark, both reprocess the same episode window, and both
        insert -- duplicating the same extracted facts.

        Returns:
            The completed :class:`ReflectionRun`.
        """
        from engram.reflection import reflect as _reflect

        with self._reflect_lock:
            run = _reflect(
                self._store,
                self._llm,
                self._decay_cfg,
                events=self._events,
                agent_id=self._agent_id,
            )
            if self._events is not None:
                self._events.emit(
                    "reflection_run",
                    self._agent_id,
                    {
                        "reflection_run_id": run.id,
                        "episodes_processed": run.episodes_processed,
                        "facts_extracted": run.facts_extracted,
                        "contradictions_resolved": run.contradictions_resolved,
                    },
                    run_id=run.id,
                )
            return run

    def reflect_async(self) -> ReflectionThread:
        """Run the reflection loop in a background thread.

        Returns:
            A started :class:`ReflectionThread`. Call ``.join()`` to wait for
            completion, then access ``.result`` for the :class:`ReflectionRun`.
        """
        thread = ReflectionThread(self)
        thread.start()
        return thread

    # ------------------------------------------------------------------
    # Forget / erasure
    # ------------------------------------------------------------------

    def forget(self, episode_id: str, *, reason: str | None = None) -> None:
        """Permanently erase a single episode from all memory structures.

        Removes the episode from the vector index, access log, and graph edges.
        This operation is irreversible. Scoped to this instance's agent_id:
        when this instance is agent-scoped, an episode_id belonging to a
        different agent (or with no agent_id at all) is treated exactly like
        an unknown id -- an agent can only forget its OWN episodes, even in
        a DB file shared with other agents. Unscoped instances (no agent_id)
        keep today's behaviour and can forget any episode.

        Args:
            episode_id: Id of the episode to erase (returned by :meth:`observe`).
            reason: Optional note for caller's audit trail (not persisted).

        Raises:
            KeyError: If no episode with this id exists, or it belongs to a
                different agent than this instance's agent_id.
        """
        if not self._store.delete_episode(episode_id, agent_id=self._agent_id):
            raise KeyError(f"Episode not found: {episode_id!r}")
        if self._events is not None:
            self._events.emit(
                "memory_forgotten", self._agent_id, {"memory_id": episode_id, "kind": "episodic"}
            )

    def forget_fact(self, fact_id: str) -> None:
        """Permanently erase a single semantic fact.

        Removes the fact row from the store. This operation is irreversible.
        Scoped to this instance's agent_id, the way :meth:`forget` is: an
        agent-scoped instance erases only the facts it wrote. A fact another
        agent wrote stays, shared or not, and so does a fact written before
        engram recorded who wrote facts, since nothing shows it is this
        agent's. An unscoped instance, the file's operator, can erase any fact.

        Args:
            fact_id: Id of the fact to erase (returned by :meth:`assert_fact`
                or produced by :meth:`reflect`).

        Raises:
            KeyError: If no fact with this id exists, or it is another agent's
                fact that this instance cannot see.
            PermissionError: If this instance can see the fact but did not
                write it.
        """
        if not self._store.delete_fact(fact_id, agent_id=self._agent_id):
            if self._store.get_fact(fact_id) is not None:
                raise PermissionError(
                    f"fact {fact_id!r} was not written by agent {self._agent_id!r}: "
                    f"only the agent that wrote it can delete it (or an instance "
                    f"opened without an agent_id, the file's operator)"
                )
            raise KeyError(f"Fact not found: {fact_id!r}")
        if self._events is not None:
            self._events.emit(
                "memory_forgotten", self._agent_id, {"memory_id": fact_id, "kind": "semantic"}
            )

    def forget_entity(self, entity_name: str) -> ForgetResult:
        """Erase all stored data about an entity (GDPR right-to-be-forgotten).

        Permanently deletes:

        - Episodes where the entity is listed in ``actors``
        - Facts where the entity appears as subject or object
        - The entity record and all graph edges connected to it

        This operation is irreversible.

        Emits one ``memory_forgotten`` event per erased memory, episodes and
        facts alike, each naming the entity whose erasure caused it. Per
        memory rather than one event for the run, because that is the shape
        :meth:`forget` and :meth:`forget_fact` already emit and the only one
        an auditor can reconcile against the ``memory_written`` events that
        created those memories: a count cannot be checked against anything.

        Args:
            entity_name: Canonical name of the entity to erase (e.g. ``"Ivan"``).

        Returns:
            :class:`ForgetResult` with counts of deleted episodes and facts.
        """
        if self._events is None:
            return self._store.forget_entity(entity_name)

        # The ids are read inside the same transaction that erases them.
        # Store.transaction() holds the store lock for the whole block, so
        # this list is exactly what forget_entity goes on to delete, and the
        # log can name every erased memory instead of reporting a count.
        with self._store.transaction():
            episode_ids = [ep.id for ep in self._store.get_episodes_by_actor(entity_name)]
            fact_ids = [fact.id for fact in self._store.get_facts_by_entity(entity_name)]
            result = self._store.forget_entity(entity_name)

        self._events.emit_many(
            "memory_forgotten",
            self._agent_id,
            [
                {"memory_id": memory_id, "kind": "episodic", "entity": entity_name}
                for memory_id in episode_ids
            ]
            + [
                {"memory_id": memory_id, "kind": "semantic", "entity": entity_name}
                for memory_id in fact_ids
            ],
        )
        return result

    # ------------------------------------------------------------------
    # Multi-agent
    # ------------------------------------------------------------------

    def list_agents(self) -> list[str]:
        """Return all distinct agent_ids that have written to this store.

        Useful for inspecting a shared store and iterating over agents.
        Episodes written without an agent_id are not included.

        Returns:
            Sorted list of agent id strings.
        """
        return self._store.list_agents()

    # ------------------------------------------------------------------
    # Export / import
    # ------------------------------------------------------------------

    def export_json(self, dest: str) -> dict[str, Any]:
        """Export the store to a JSON file.

        Exports episodes, facts, entities, and graph edges. Access log and
        reflection records are omitted (operational data, not portable).

        Scoped to this instance's ``agent_id``: episodes and edges are filtered
        to it, matching every other read path. Facts and entities are shared
        across agents by design and are exported whole. An unscoped instance
        exports the entire store, so open the file without an ``agent_id`` to
        dump everything.

        Args:
            dest: File path to write. Extension ``.json`` recommended.

        Returns:
            The exported document as a plain dict.
        """
        from engram.export import export_json

        return export_json(self, dest)

    def import_json(self, src: str, *, merge: bool = False) -> dict[str, int]:
        """Import from a JSON file produced by :meth:`export_json`.

        Args:
            src: Path to the JSON file.
            merge: If ``True``, skip duplicate ids instead of raising.

        Returns:
            Dict with counts of inserted rows per table:
            ``{"episodes": N, "facts": N, "entities": N, "edges": N}``.
        """
        from engram.export import import_json

        return import_json(self, src, merge=merge)

    def backup(self, dest: str | Path) -> None:
        """Create a consistent hot backup of the store to *dest*.

        Uses SQLite's built-in online backup API, which is safe to call while
        the database is open and actively written to.  The destination file
        is created (or overwritten) as a complete, self-contained copy of the
        current database, including all WAL frames.

        A backup is a copy of the whole file and cannot be filtered, so an
        agent-scoped instance is refused rather than handed every other agent's
        raw episodes. Open the store without an ``agent_id`` for a whole-file
        backup, or use :meth:`export_json` for this agent's own data.

        Args:
            dest: File path for the backup. Parent directory must exist.
                  Use a ``.engram`` extension by convention.

        Raises:
            ValueError: If this instance is scoped to an ``agent_id``.
        """
        if self._agent_id is not None:
            raise ValueError(
                f"backup() copies the whole file, including every other agent's "
                f"data, so it is refused on an instance scoped to "
                f"agent_id={self._agent_id!r}. Open the store without an "
                f"agent_id to back up the file, or use export_json() to write "
                f"this agent's own episodes and edges."
            )
        self._store.flush_access_log()
        _mod: Any = _sqlite_module(self._key)
        raw = _mod.connect(str(dest))
        target = cast(sqlite3.Connection, raw)
        if self._key is not None:
            _apply_key(target, self._key)
        try:
            self._conn.backup(target)
        finally:
            target.close()

    def rekey(self, new_key: str | None) -> None:
        """Change or remove the encryption passphrase (SQLCipher only).

        Args:
            new_key: New passphrase, or ``None`` to remove encryption.

        Raises:
            ValueError: If the database was not opened with a key.
        """
        if self._key is None:
            raise ValueError(
                "rekey() is only valid on encrypted databases. "
                "To encrypt a plain database, use export_json() + a new Engram(key=...)."
            )
        if new_key is not None:
            key_hex = new_key.encode().hex()
            self._conn.execute(f"PRAGMA rekey = \"x'{key_hex}'\"")
        else:
            self._conn.execute("PRAGMA rekey = ''")
        self._key = new_key

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def decay(self) -> int:
        """Recompute importance scores for all episodes (synchronous).

        Returns:
            Number of episodes updated.
        """
        return run_decay(self._store, self._decay_cfg)

    def compress(
        self,
        *,
        max_episodes: int = 1000,
        importance_threshold: float = 0.3,
        batch_size: int = 20,
    ) -> CompressionRun:
        """Compress low-importance episodes into LLM-generated summaries.

        Selects episodes whose ``importance_score`` is below
        *importance_threshold*, groups them into batches of *batch_size*,
        calls the LLM to produce a single summary paragraph per batch, stores
        each summary as a new episode (with ``summary_of`` pointing to the
        originals), then hard-deletes the originals.

        No-op if no LLM adapter was provided or the store has fewer than
        *max_episodes* episodes.

        Emits one ``memory_written`` for each summary (through
        :meth:`observe`) and one ``memory_forgotten`` for each source episode
        it hard-deletes, the latter naming the summary that replaced it.

        Args:
            max_episodes: Only compress when the store exceeds this count.
                Protects small stores from premature lossy compression.
            importance_threshold: Episodes with ``importance_score`` below
                this value are candidates for compression (default 0.3).
            batch_size: Number of episodes grouped into each summary.

        Returns:
            :class:`CompressionRun` with counts of removed episodes and
            created summaries.
        """
        if self._llm is None:
            return CompressionRun(episodes_removed=0, summaries_created=0)

        total = self._store.episode_count()
        if total <= max_episodes:
            return CompressionRun(episodes_removed=0, summaries_created=0)

        candidates = self._store.get_episodes_below_importance(importance_threshold)
        if not candidates:
            return CompressionRun(episodes_removed=0, summaries_created=0)

        removed = 0
        created = 0
        total_tokens = 0

        for i in range(0, len(candidates), batch_size):
            batch = candidates[i : i + batch_size]
            summary_text, tokens = self._llm.summarise(batch)
            total_tokens += tokens

            # Stamp the summary with the newest timestamp it covers, not with
            # now. Compression hard-deletes the originals, so a summary dated
            # today would leave the period it describes empty: an as_of query
            # into that window would find neither the originals (gone) nor
            # their summary (still in the future).
            # A summary of quarantined episodes is quarantined too, or
            # compression would launder the mark away with the originals.
            summary_ep_id = self.observe(
                summary_text,
                tags=["summary"],
                salience=max(ep.salience for ep in batch),
                timestamp=max(ep.timestamp for ep in batch),
                quarantined=any(ep.quarantined for ep in batch),
            )
            # Update summary_of field on the new episode
            batch_ids = [ep.id for ep in batch]
            self._store.set_summary_of(summary_ep_id, batch_ids)

            # A compression run is a deletion and a creation in one step. The
            # creation is already in the log (self.observe above emitted a
            # memory_written for the summary); without these the run reads as
            # pure creation and the erasures are invisible. Each one names the
            # summary that replaced it, which is the only link between the two
            # halves once the source episode is gone.
            deleted_ids: list[str] = []
            for ep in batch:
                if self._store.delete_episode(ep.id):
                    deleted_ids.append(ep.id)
                    removed += 1
            if self._events is not None:
                self._events.emit_many(
                    "memory_forgotten",
                    self._agent_id,
                    [
                        {"memory_id": ep_id, "kind": "episodic", "replaced_by": summary_ep_id}
                        for ep_id in deleted_ids
                    ],
                )
            created += 1

        return CompressionRun(
            episodes_removed=removed,
            summaries_created=created,
            model_used=self._llm.model_name,
            cost_tokens=total_tokens,
        )

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Flush buffered access log entries and close the database connection."""
        self._store.flush_access_log()
        self._conn.close()

    def __enter__(self) -> Engram:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
