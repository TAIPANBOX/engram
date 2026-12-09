"""SQLite schema definition and migration runner."""

from __future__ import annotations

import contextlib
import re
import sqlite3
import warnings

import sqlite_vec  # type: ignore[import-untyped]

# Collect all OperationalError types that may appear depending on which
# sqlite backend is in use (sqlite3 vs sqlcipher3.dbapi2).
_OP_ERRORS: tuple[type[BaseException], ...] = (sqlite3.OperationalError,)
try:
    import sqlcipher3.dbapi2 as _sc

    _OP_ERRORS = (*_OP_ERRORS, _sc.OperationalError)
except ImportError:
    pass

# Embedding dimension for bge-small-en-v1.5
DEFAULT_DIM: int = 384

# Schema generation, stamped into the file header (PRAGMA user_version, which
# nothing else in engram uses and SQLite leaves at 0). It answers one question
# in constant time: has this store already been through the migrations below?
#
# Generation 1 is the FTS rebuild. A store sitting at 0 is either new or was
# last opened by a version whose FTS backfill silently did nothing, and both
# want the same treatment: one rebuild.
#
# Generation 2 adds the three fact columns behind a person's-word priority and
# refutation: ``provenance``, ``refuted_by`` and ``undermined_by``. All three
# are nullable with no default, so nothing is rewritten and a row written
# before them reads as no recorded source, not refuted and not marked.
#
# Generation 3 adds the five episode columns behind source freshness:
# ``source``, ``owner``, ``verified_at``, ``valid_until`` and
# ``verified_sha256``, plus an index on ``source`` (a refreshed copy looks up
# its source's last verification) and on ``valid_until`` (recall counts what
# has expired to size its over-fetch). All five are nullable with no default,
# so nothing is rewritten and a row written before them reads as unverified
# and never expires.
#
# Each generation is its own step, run when the marker is below its number and
# stamping the marker as its last act. A store at 1 therefore runs only the
# second, and an interrupted run leaves the marker behind so the step repeats,
# which costs a pass rather than a half-migrated store.
_FTS_REBUILT_AT = 1
_FACT_TRUST_AT = 2
_SOURCE_FRESHNESS_AT = 3
_SCHEMA_VERSION = 3

# vec0 preallocates one chunk per partition, so the value trades scan speed
# against wasted space in stores with many small agents. Measured at 50k
# vectors / 384 dim: chunk_size=128 scans ~4% slower than the 1024 default,
# while 50 single-episode agents cost 10 MB instead of 80 MB.
_VEC_CHUNK_SIZE = 128


def _vec_ddl(dim: int) -> str:
    """DDL for the vector index.

    ``agent_id`` is a partition key and ``ts`` a metadata column so that
    scoped and ``as_of`` recall are resolved *inside* the KNN scan. Both used
    to be applied in an outer JOIN, which could only ever cut into an already
    chosen global top-k: an agent whose episodes were not globally nearest got
    an empty result instead of its own nearest ones.

    One trap for anyone editing the recall queries: a KNN constrained by
    ``agent_id IS NULL`` returns an empty result rather than the unscoped
    rows, and raises nothing. Episodes written without an agent live in the
    NULL partition and are reached by omitting the constraint entirely, which
    is what an unscoped store does.
    """
    return (
        "CREATE VIRTUAL TABLE vec_episodes USING vec0("
        "agent_id text partition key, "
        "ts text, "
        f"embedding float[{dim}], "
        f"chunk_size={_VEC_CHUNK_SIZE})"
    )


_DDL = """
CREATE TABLE IF NOT EXISTS episodes (
    id              TEXT PRIMARY KEY,
    content         TEXT NOT NULL,
    timestamp       DATETIME NOT NULL,
    actors          JSON DEFAULT '[]',
    tags            JSON DEFAULT '[]',
    salience        REAL DEFAULT 0.5,
    emotional_valence REAL DEFAULT 0.0,
    summary_of      JSON DEFAULT '[]',
    importance_score REAL NOT NULL DEFAULT 1.0,
    agent_id        TEXT DEFAULT NULL,
    provenance      TEXT DEFAULT NULL,
    quarantined     INTEGER DEFAULT NULL,
    source          TEXT DEFAULT NULL,
    owner           TEXT DEFAULT NULL,
    verified_at     DATETIME DEFAULT NULL,
    valid_until     DATETIME DEFAULT NULL,
    verified_sha256 TEXT DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS facts (
    id              TEXT PRIMARY KEY,
    subject         TEXT NOT NULL,
    predicate       TEXT NOT NULL,
    object          TEXT NOT NULL,
    valid_from      DATETIME NOT NULL,
    valid_to        DATETIME,
    recorded_at     DATETIME NOT NULL,
    superseded_at   DATETIME,
    superseded_by   TEXT REFERENCES facts(id),
    confidence      REAL NOT NULL DEFAULT 1.0,
    derived_from    JSON DEFAULT '[]',
    extracted_by    TEXT REFERENCES reflections(id),
    agent_id        TEXT DEFAULT NULL,
    shared          INTEGER DEFAULT NULL,
    quarantined     INTEGER DEFAULT NULL,
    provenance      TEXT DEFAULT NULL,
    refuted_by      TEXT DEFAULT NULL,
    undermined_by   JSON DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS entities (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    type        TEXT NOT NULL,
    aliases     JSON DEFAULT '[]',
    first_seen  DATETIME,
    last_seen   DATETIME
);

CREATE TABLE IF NOT EXISTS edges (
    src_id      TEXT NOT NULL,
    dst_id      TEXT NOT NULL,
    relation    TEXT NOT NULL,
    weight      REAL NOT NULL DEFAULT 1.0,
    created_at  DATETIME NOT NULL,
    agent_id    TEXT DEFAULT NULL,
    PRIMARY KEY (src_id, dst_id, relation)
);

CREATE TABLE IF NOT EXISTS reflections (
    id                      TEXT PRIMARY KEY,
    started_at              DATETIME NOT NULL,
    finished_at             DATETIME,
    episodes_processed      INTEGER DEFAULT 0,
    facts_extracted         INTEGER DEFAULT 0,
    contradictions_resolved INTEGER DEFAULT 0,
    model_used              TEXT,
    cost_tokens             INTEGER DEFAULT 0,
    agent_id                TEXT DEFAULT NULL
);

CREATE TABLE IF NOT EXISTS access_log (
    memory_id   TEXT NOT NULL,
    accessed_at DATETIME NOT NULL,
    query       TEXT,
    rank        INTEGER,
    agent_id    TEXT DEFAULT NULL
);
"""


def _repartition_vec_episodes(conn: sqlite3.Connection, dim: int) -> None:
    """Rebuild a pre-v2.3 flat vec0 table as a partitioned one.

    A vec0 table's partition keys and metadata columns are fixed at creation,
    so the only way forward for an existing store is to copy the vectors out,
    drop the table, and re-insert them alongside the ``agent_id`` and
    ``timestamp`` their episodes already carry. Runs once per store, costs one
    O(N) pass, and holds every vector in memory while it does: the vectors have
    to be read before the table they live in can be dropped.

    Orphan vectors (no surviving episode row) keep a NULL partition, exactly
    where an unscoped write would have put them, and an empty ``ts``: vec0
    accepts NULL in a partition key but rejects it in a TEXT metadata column.
    The empty string never reaches a result, because every search path inner
    joins ``episodes`` and an orphan has no row there to join to.

    The rebuild runs in one explicit transaction. Without it the DROP commits
    on its own, and a process that dies before the re-insert lands leaves a
    store whose episodes still hold their text but have lost every embedding,
    with no way to recompute them short of export and re-import. SQLite makes
    DDL transactional, so an interrupted migration rolls back to the flat
    table and simply runs again on the next open.
    """
    warnings.warn(
        "Rebuilding the vector index in the partitioned layout introduced in "
        "v2.3. This runs once and preserves every vector, but the rewritten "
        "file needs sqlite-vec >= 0.1.6 and will not open in an older install. "
        "Copy the file first if it has to stay readable by one.",
        UserWarning,
        stacklevel=3,
    )
    rows = conn.execute(
        "SELECT v.rowid, e.agent_id, COALESCE(e.timestamp, ''), v.embedding "
        "FROM vec_episodes v LEFT JOIN episodes e ON e.rowid = v.rowid"
    ).fetchall()
    conn.commit()  # close any implicit transaction so BEGIN is legal
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute("DROP TABLE vec_episodes")
        conn.execute(_vec_ddl(dim))
        conn.executemany(
            "INSERT INTO vec_episodes(rowid, agent_id, ts, embedding) VALUES (?, ?, ?, ?)",
            rows,
        )
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


def _rebuild_fts_once(conn: sqlite3.Connection) -> None:
    """Index the episodes that predate the FTS table, once per store.

    The backfill this replaces read:

        INSERT INTO fts_episodes(rowid, content)
        SELECT rowid, content FROM episodes
        WHERE rowid NOT IN (SELECT rowid FROM fts_episodes)

    which looks like it indexes whatever is missing and in fact indexes
    nothing, on any store, ever. ``fts_episodes`` is an external-content table
    (``content='episodes'``), so an unqualified scan of it reads THROUGH to the
    content table: ``SELECT rowid FROM fts_episodes`` returns every episode
    rowid whether or not it is indexed, and ``NOT IN`` therefore excludes every
    row. Counting the index the same way gives the same wrong answer, so it is
    not a safe way to detect the state either, and the same trap is waiting for
    the next person who tries. Only the ``fts_episodes_docsize`` shadow table
    holds a true count, and reading FTS5 internals to decide whether to call a
    documented FTS5 command is a worse bargain than a header field.

    ``'rebuild'`` is the FTS5 idiom for this and it does work, but it reindexes
    the whole table. This store is documented to hold 100k episodes, where a
    rebuild measured 0.20 s against 5.4 microseconds for the PRAGMA read, so it
    is gated rather than run on every open.

    The rebuild lands before the stamp deliberately. Both statements normally
    commit together with the rest of the migration, but if that is ever untrue
    the surviving order is the safe one: an interrupted run leaves the marker
    unset and rebuilds again next time, which costs a pass. The reverse would
    mark a half-built index as done, which costs the index.
    """
    if int(conn.execute("PRAGMA user_version").fetchone()[0]) >= _FTS_REBUILT_AT:
        return
    conn.execute("INSERT INTO fts_episodes(fts_episodes) VALUES('rebuild')")
    conn.execute(f"PRAGMA user_version = {_FTS_REBUILT_AT:d}")


def _add_fact_trust_columns_once(conn: sqlite3.Connection) -> None:
    """Add ``facts.provenance``, ``refuted_by`` and ``undermined_by``, once per store.

    A new store already has them from ``_DDL``, so for it the three ALTERs fail
    with a duplicate column and are suppressed, exactly as the older backfills
    above are. The marker is what makes the step cheap on every later open and
    what a test can observe: with it set the step does not run, with it behind
    the step does.

    The columns go in before the stamp, deliberately. Both normally commit
    together with the rest of ``migrate()``, but if that is ever untrue the
    surviving order is the safe one: an interrupted run leaves the marker behind
    and the step runs again, which the suppressed ALTERs make harmless.
    """
    if int(conn.execute("PRAGMA user_version").fetchone()[0]) >= _FACT_TRUST_AT:
        return
    for column in (
        "provenance TEXT DEFAULT NULL",
        "refuted_by TEXT DEFAULT NULL",
        "undermined_by JSON DEFAULT NULL",
    ):
        with contextlib.suppress(*_OP_ERRORS):
            conn.execute(f"ALTER TABLE facts ADD COLUMN {column}")
    conn.execute(f"PRAGMA user_version = {_FACT_TRUST_AT:d}")


def _add_source_freshness_columns_once(conn: sqlite3.Connection) -> None:
    """Add the five episode freshness columns and their two indexes, once per store.

    The same shape as :func:`_add_fact_trust_columns_once`: a new store already
    has the columns from ``_DDL``, so the ALTERs fail as duplicates and are
    suppressed; the indexes are ``IF NOT EXISTS``; the stamp goes last, so an
    interrupted run repeats the step rather than marking it done. The indexes
    live here and not beside the older ones in :func:`migrate`, because they
    name columns that only exist once this step has run.
    """
    if int(conn.execute("PRAGMA user_version").fetchone()[0]) >= _SOURCE_FRESHNESS_AT:
        return
    for column in (
        "source TEXT DEFAULT NULL",
        "owner TEXT DEFAULT NULL",
        "verified_at DATETIME DEFAULT NULL",
        "valid_until DATETIME DEFAULT NULL",
        "verified_sha256 TEXT DEFAULT NULL",
    ):
        with contextlib.suppress(*_OP_ERRORS):
            conn.execute(f"ALTER TABLE episodes ADD COLUMN {column}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_source ON episodes(source)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_valid_until ON episodes(valid_until)")
    conn.execute(f"PRAGMA user_version = {_SOURCE_FRESHNESS_AT:d}")


def migrate(conn: sqlite3.Connection, dim: int = DEFAULT_DIM) -> None:
    """Create all tables and the vector index. Idempotent — safe to call repeatedly."""
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    conn.executescript(_DDL)

    # Backfill columns for databases created before v0.2/v0.3.
    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("ALTER TABLE episodes ADD COLUMN importance_score REAL NOT NULL DEFAULT 1.0")
    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("ALTER TABLE facts ADD COLUMN extracted_by TEXT REFERENCES reflections(id)")

    # Backfill columns for databases created before v1.3 (multi-agent).
    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("ALTER TABLE episodes ADD COLUMN agent_id TEXT DEFAULT NULL")
    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("ALTER TABLE reflections ADD COLUMN agent_id TEXT DEFAULT NULL")
    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("ALTER TABLE access_log ADD COLUMN agent_id TEXT DEFAULT NULL")

    # Provenance: where each observation came from. Added with no default, so
    # every row written before this column existed is NULL, and NULL reads as
    # 'unknown' (see Episode.from_row). Nothing is rewritten.
    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("ALTER TABLE episodes ADD COLUMN provenance TEXT DEFAULT NULL")

    # Scope and quarantine (F-007 of the 2026-10-17 review). Added with no
    # default, like provenance, so nothing is rewritten and no row is lost.
    # NULL is what tells a row written before this change from one written
    # after it, and it reads as the least trusted answer: an old episode as
    # quarantined with unknown provenance (any caller could claim any source
    # then), an old fact as quarantined, visible to every agent as every fact
    # was, and owned by nobody, so no agent-scoped instance can delete it.
    # See Episode.from_row and Fact.from_row.
    for table, column in (
        ("episodes", "quarantined INTEGER DEFAULT NULL"),
        ("facts", "agent_id TEXT DEFAULT NULL"),
        ("facts", "shared INTEGER DEFAULT NULL"),
        ("facts", "quarantined INTEGER DEFAULT NULL"),
    ):
        with contextlib.suppress(*_OP_ERRORS):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")

    # Backfill the edge agent scope (added in v2.2): episode->entity edges are
    # private to the agent that created them, so spreading activation stays
    # within an agent while entities/facts remain shared.
    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("ALTER TABLE edges ADD COLUMN agent_id TEXT DEFAULT NULL")

    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_agent ON episodes(agent_id)")
    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_agent ON edges(agent_id)")
    with contextlib.suppress(*_OP_ERRORS):
        conn.execute("CREATE INDEX IF NOT EXISTS idx_facts_agent_id ON facts(agent_id)")

    # The vec0 dimension and layout are baked in at creation, so an existing
    # table is inspected rather than recreated.
    row = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'vec_episodes'").fetchone()
    existing = row[0] if row is not None and row[0] else None

    if existing is None:
        conn.execute(_vec_ddl(dim))
    else:
        # Guard against re-opening an existing store with a different embedder:
        # the vec0 dimension is immutable, so a mismatch would silently corrupt
        # search (inserts/queries with wrong-size vectors). Fail loudly instead.
        match = re.search(r"float\[(\d+)\]", existing)
        if match is not None and int(match.group(1)) != dim:
            raise ValueError(
                f"embedding dimension mismatch: this store was created with "
                f"dim={match.group(1)}, but the current embedder produces dim={dim}. "
                f"Open the store with the original embedder model, or export and "
                f"re-import to re-embed with the new model."
            )
        if "partition key" not in existing:
            _repartition_vec_episodes(conn, dim)

    # FTS5 full-text index over episode content (added in v2.1).
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS fts_episodes "
        "USING fts5(content, content='episodes', content_rowid='rowid')"
    )
    # Index any pre-existing episodes that predate this migration.
    _rebuild_fts_once(conn)
    # Then the fact trust columns, then the source freshness columns, which
    # stamp the marker to its final value.
    _add_fact_trust_columns_once(conn)
    _add_source_freshness_columns_once(conn)
    conn.commit()
