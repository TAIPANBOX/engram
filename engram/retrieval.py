"""Retrieval logic: maps a query string to a ranked list of SearchResults."""

from __future__ import annotations

from datetime import UTC, datetime

from engram.embedder import Embedder
from engram.freshness import freshness_of
from engram.models import SearchResult
from engram.store import Store


def recall(
    query: str,
    k: int,
    store: Store,
    embedder: Embedder,
    *,
    mode: str = "hybrid",
    depth: int = 2,
    decay: float = 0.5,
    alpha: float = 0.6,
    beta: float = 0.3,
    gamma: float = 0.1,
    vector_weight: float = 0.5,
    fts_weight: float = 0.5,
    as_of: datetime | None = None,
    agent_id: str | None = None,
    candidate_limit: int | None = None,
    include_expired: bool = False,
) -> list[SearchResult]:
    """Return the top-k episodes most similar to *query*.

    Args:
        query: Natural-language search query.
        k: Maximum number of results.
        store: Active store instance.
        embedder: Embedder for the query.
        mode: ``"hybrid"`` (default) blends BM25 with cosine, ``"cosine"`` is
            vector similarity alone, ``"spreading"`` walks the entity graph.
        depth: BFS hops for spreading mode.
        decay: Activation decay per hop for spreading mode.
        alpha: Cosine weight in spreading score.
        beta: Graph activation weight in spreading score.
        gamma: Importance weight in spreading score.
        vector_weight: Cosine fraction for hybrid mode (default 0.5).
        fts_weight: BM25 fraction for hybrid mode (default 0.5).
        as_of: If set, only episodes with timestamp <= as_of are considered.
        agent_id: If set, restrict results to this agent. None searches all agents.
        include_expired: Return documents whose verification has ended, marked
            ``expired``. By default they are left out.

    Returns:
        List of :class:`SearchResult` ordered by descending score, each with
        its :attr:`~engram.models.SearchResult.freshness` judged at ``as_of``,
        or now when ``as_of`` is not set.
    """
    now = datetime.now(tz=UTC)
    at = as_of if as_of is not None else now
    if at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    drop_expired_at = None if include_expired else at

    if mode == "spreading":
        from engram.graph import spreading_recall

        spread = spreading_recall(
            query,
            k,
            store,
            embedder,
            depth=depth,
            decay=decay,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            as_of=as_of,
            agent_id=agent_id,
            drop_expired_at=drop_expired_at,
        )
        for result in spread:
            result.freshness = freshness_of(result.episode, at)
        return spread

    query_vec = embedder.embed(query)

    if mode == "hybrid":
        hits = store.search_episodes_hybrid(
            query,
            query_vec,
            k,
            vector_weight=vector_weight,
            fts_weight=fts_weight,
            agent_id=agent_id,
            candidate_limit=candidate_limit,
            as_of=as_of,
            drop_expired_at=drop_expired_at,
        )
    elif as_of is not None:
        hits = store.search_episodes_as_of(
            query_vec, k, as_of, agent_id=agent_id, drop_expired_at=drop_expired_at
        )
    else:
        hits = store.search_episodes(
            query_vec, k, agent_id=agent_id, drop_expired_at=drop_expired_at
        )

    results: list[SearchResult] = []
    for rank, (ep, score, dist) in enumerate(hits):
        store.log_access(ep.id, now, query, rank)
        results.append(
            SearchResult(
                episode=ep,
                score=score,
                distance=dist,
                importance=ep.importance_score,
                freshness=freshness_of(ep, at),
            )
        )
    return results
