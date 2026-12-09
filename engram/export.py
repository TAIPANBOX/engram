"""JSON export and import for Engram stores."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from engram.freshness import check_owner, check_source, is_sha256_hex
from engram.models import check_fact_provenance, check_provenance, parse_stored_datetime

if TYPE_CHECKING:
    from engram.core import Engram


def export_json(mem: Engram, dest: str | Path) -> dict[str, Any]:
    """Export the store to a JSON file and return the document.

    The export contains episodes, facts, entities, and graph edges. It is
    suitable for backup, migration between stores, or offline inspection.
    Access log and reflection run records are not exported (operational data).

    Scoped to *mem*'s ``agent_id``, so an export can never carry more than the
    instance can already read. Episodes and edges carry an ``agent_id`` and are
    filtered to it; both are scoped on every other read path (``get_episode``,
    ``recall``, ``prune_episodes``, ``decay``, ``get_neighbors``), and export
    was the one path that was not. Facts are filtered the way every fact read
    is: the instance's own facts, the facts their writers shared, and the facts
    written before sharing was recorded; another agent's private fact is left
    out. Entities have no ``agent_id`` column and are exported whole. An
    unscoped instance exports everything, which is what an operator taking a
    whole-store dump opens.

    The ``quarantined`` flag of episodes and the owner, ``shared`` and
    ``quarantined`` of facts are exported as stored, NULL included, so an
    import keeps a row written before those existed reading the way it read
    here. So are a fact's ``provenance``, ``refuted_by`` and ``undermined_by``:
    dropping them would quietly turn a person's fact into one anything can
    close, and a refuted fact back into one that merely ended. An episode's
    ``source``, ``owner``, ``verified_at``, ``valid_until`` and
    ``verified_sha256`` are exported too, so a verified document stays
    verified across a copy and an unverified one stays unverified.

    Args:
        mem: Open Engram instance to export from.
        dest: Path to write the JSON file. Parent directory must exist.

    Returns:
        The exported document as a plain dict.
    """
    mem._store.flush_access_log()
    conn = mem._store._conn

    agent_id = mem._agent_id
    scope = "WHERE agent_id = ?" if agent_id is not None else ""
    scope_params: tuple[Any, ...] = (agent_id,) if agent_id is not None else ()

    episodes = [
        dict(row)
        for row in conn.execute(
            "SELECT id, content, timestamp, actors, tags, salience, "
            "emotional_valence, summary_of, importance_score, agent_id, provenance, "
            "quarantined, source, owner, verified_at, valid_until, verified_sha256 "
            f"FROM episodes {scope} ORDER BY timestamp ASC",
            scope_params,
        ).fetchall()
    ]

    visible, visible_params = mem._store._fact_visibility()
    facts = [
        dict(row)
        for row in conn.execute(
            "SELECT id, subject, predicate, object, valid_from, valid_to, "
            "recorded_at, superseded_at, superseded_by, confidence, "
            "derived_from, extracted_by, agent_id, shared, quarantined, "
            "provenance, refuted_by, undermined_by "
            f"FROM facts WHERE 1=1{visible} ORDER BY valid_from ASC",
            visible_params,
        ).fetchall()
    ]

    entities = [
        dict(row)
        for row in conn.execute(
            "SELECT id, name, type, aliases, first_seen, last_seen FROM entities ORDER BY name ASC"
        ).fetchall()
    ]

    edges = [
        dict(row)
        for row in conn.execute(
            "SELECT src_id, dst_id, relation, weight, created_at, agent_id "
            f"FROM edges {scope} ORDER BY created_at ASC",
            scope_params,
        ).fetchall()
    ]

    doc: dict[str, Any] = {
        "engram_export_version": 1,
        "exported_at": datetime.now(tz=UTC).isoformat(),
        "counts": {
            "episodes": len(episodes),
            "facts": len(facts),
            "entities": len(entities),
            "edges": len(edges),
        },
        "episodes": episodes,
        "facts": facts,
        "entities": entities,
        "edges": edges,
    }

    Path(dest).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


_VERIFICATION_KEYS = ("owner", "verified_at", "valid_until", "verified_sha256")


def _check_imported_freshness(ep: dict[str, Any]) -> None:
    """Refuse an episode whose freshness fields are malformed, else default them.

    A document is a file anybody can edit, so its verification is checked the
    way a write is: the four verification fields all present or all absent,
    both dates readable, the expiry after the verification, the hash a SHA-256
    digest, and no control characters in owner or source. Whether the hash
    matches the content is not checked here: a copy that does not match is
    imported and reads as ``changed``, which is what it is.
    """
    for key in ("source", *_VERIFICATION_KEYS):
        ep.setdefault(key, None)
    where = f"episode {ep.get('id')!r}"
    try:
        check_source(ep["source"])
        given = [ep[key] is not None for key in _VERIFICATION_KEYS]
        if not any(given):
            return
        if not all(given):
            raise ValueError("owner, verified_at, valid_until and verified_sha256 go together")
        check_owner(ep["owner"])
        verified_at = parse_stored_datetime(ep["verified_at"])
        valid_until = parse_stored_datetime(ep["valid_until"])
        if verified_at is None or valid_until is None:
            raise ValueError("verified_at and valid_until must be ISO 8601 datetimes")
        if valid_until <= verified_at:
            raise ValueError("valid_until must be after verified_at")
        if not is_sha256_hex(ep["verified_sha256"]):
            raise ValueError("verified_sha256 must be a lowercase SHA-256 hex digest")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: {exc}") from exc


def import_json(mem: Engram, src: str | Path, *, merge: bool = False) -> dict[str, int]:
    """Import episodes, facts, entities, and edges from a JSON export file.

    Rows keep the ``agent_id`` recorded in the document rather than being
    re-stamped with *mem*'s own scope, which is what makes a migration between
    stores preserve who wrote what. The consequence is worth knowing: importing
    a document that names another agent writes rows this instance cannot then
    read back through its own scoped recall.

    Args:
        mem: Open Engram instance to import into.
        src: Path to the JSON file produced by :func:`export_json`.
        merge: If ``False`` (default), raises ``ValueError`` when an episode or
            fact id already exists in the target store. If ``True``, skips
            duplicate ids silently (useful for merging two stores).

    Returns:
        Dict with counts of inserted rows per table.
    """
    doc: dict[str, Any] = json.loads(Path(src).read_text(encoding="utf-8"))

    version = doc.get("engram_export_version", 0)
    if version != 1:
        raise ValueError(f"Unsupported export version: {version!r}")

    conn = mem._store._conn
    counts: dict[str, int] = {"episodes": 0, "facts": 0, "entities": 0, "edges": 0}

    on_conflict = "OR IGNORE" if merge else "OR ABORT"

    # Every fact is checked before anything is written, so a refused document
    # does not leave part of itself behind in the open transaction.
    for fact in doc.get("facts", []):
        # Owner, sharing and quarantine are absent from a document written
        # before they existed, and import as NULL: visible to every agent,
        # owned by none, read as quarantined. Provenance, refutation and marks
        # are absent from one written before those existed, and import as
        # NULL: no recorded source, not refuted, not marked.
        for key in (
            "agent_id",
            "shared",
            "quarantined",
            "provenance",
            "refuted_by",
            "undermined_by",
        ):
            fact.setdefault(key, None)
        if fact["provenance"] is not None:
            try:
                check_fact_provenance(fact["provenance"])
            except ValueError as exc:
                raise ValueError(f"fact {fact['id']!r}: provenance: {exc}") from exc
        if fact["refuted_by"] is not None:
            try:
                check_provenance(fact["refuted_by"])
            except ValueError as exc:
                raise ValueError(f"fact {fact['id']!r}: refuted_by: {exc}") from exc

    # Every episode is checked before any is written, as the facts are above.
    for ep in doc.get("episodes", []):
        # A document exported before provenance existed has no such key. It
        # imports as NULL, which reads as unknown, never as a trusted source.
        ep.setdefault("provenance", None)
        if ep["provenance"] is not None:
            check_provenance(ep["provenance"])
        # The same for the quarantine mark: a document written before it
        # existed imports as NULL, which reads as quarantined.
        ep.setdefault("quarantined", None)
        # And for the freshness fields: absent, they import as NULL, which
        # reads as unverified and never expires.
        _check_imported_freshness(ep)

    for ep in doc.get("episodes", []):
        conn.execute(
            f"INSERT {on_conflict} INTO episodes "
            "(id, content, timestamp, actors, tags, salience, emotional_valence, "
            "summary_of, importance_score, agent_id, provenance, quarantined, source, "
            "owner, verified_at, valid_until, verified_sha256) "
            "VALUES (:id, :content, :timestamp, :actors, :tags, :salience, "
            ":emotional_valence, :summary_of, :importance_score, :agent_id, :provenance, "
            ":quarantined, :source, :owner, :verified_at, :valid_until, :verified_sha256)",
            ep,
        )
        if conn.execute("SELECT changes()").fetchone()[0]:
            # Embeddings aren't carried in the export, so re-embed the content
            # here. Both the vec0 index and the FTS index must be populated or
            # the imported episode is invisible to vector / hybrid recall.
            embedding = mem._embedder.embed(ep["content"]).astype(np.float32).tobytes()
            rowid = conn.execute("SELECT rowid FROM episodes WHERE id = ?", (ep["id"],)).fetchone()[
                0
            ]
            conn.execute(
                "INSERT OR IGNORE INTO vec_episodes(rowid, agent_id, ts, embedding) "
                "VALUES (?, ?, ?, ?)",
                (rowid, ep["agent_id"], ep["timestamp"], embedding),
            )
            conn.execute(
                "INSERT OR IGNORE INTO fts_episodes(rowid, content) VALUES (?, ?)",
                (rowid, ep["content"]),
            )
            counts["episodes"] += 1

    for fact in doc.get("facts", []):
        conn.execute(
            f"INSERT {on_conflict} INTO facts "
            "(id, subject, predicate, object, valid_from, valid_to, recorded_at, "
            "superseded_at, superseded_by, confidence, derived_from, extracted_by, "
            "agent_id, shared, quarantined, provenance, refuted_by, undermined_by) "
            "VALUES (:id, :subject, :predicate, :object, :valid_from, :valid_to, "
            ":recorded_at, :superseded_at, :superseded_by, :confidence, "
            ":derived_from, :extracted_by, :agent_id, :shared, :quarantined, "
            ":provenance, :refuted_by, :undermined_by)",
            fact,
        )
        if conn.execute("SELECT changes()").fetchone()[0]:
            counts["facts"] += 1

    for entity in doc.get("entities", []):
        conn.execute(
            f"INSERT {on_conflict} INTO entities "
            "(id, name, type, aliases, first_seen, last_seen) "
            "VALUES (:id, :name, :type, :aliases, :first_seen, :last_seen)",
            entity,
        )
        if conn.execute("SELECT changes()").fetchone()[0]:
            counts["entities"] += 1

    for edge in doc.get("edges", []):
        # Older exports (v1, pre-edge-scoping) have no agent_id; default it.
        edge.setdefault("agent_id", None)
        conn.execute(
            f"INSERT {on_conflict} INTO edges "
            "(src_id, dst_id, relation, weight, created_at, agent_id) "
            "VALUES (:src_id, :dst_id, :relation, :weight, :created_at, :agent_id)",
            edge,
        )
        if conn.execute("SELECT changes()").fetchone()[0]:
            counts["edges"] += 1

    conn.commit()
    return counts
