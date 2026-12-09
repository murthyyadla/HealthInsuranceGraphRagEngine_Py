"""Handbook retrieval over the index built by the ingest-handbook command."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from myhealthinsure.adapter.vectorstore import metadata
from myhealthinsure.adapter.vectorstore.chroma import HandbookVectorStore
from myhealthinsure.domain.errors import HandbookUnavailableError
from myhealthinsure.domain.ports import HandbookRetriever
from myhealthinsure.log import kv

log = logging.getLogger(__name__)


class VectorStoreHandbookRetriever(HandbookRetriever):
    """Limited to chunks tagged with the member's plan (metadata.PLAN_KEY). ``index`` gives the handbook
    store, or None while no index has been built."""

    def __init__(self, index: Callable[[], HandbookVectorStore | None], top_k: int) -> None:
        self._index = index
        self._top_k = top_k

    def retrieve(self, plan_id: str, query: str) -> list[str]:
        started = time.monotonic()
        try:
            store = self._index()
            if store is None:
                return []
            where = {metadata.PLAN_KEY: {"$eq": metadata.plan_key(plan_id)}}
            passages = store.similarity_search(query, self._top_k, where)
        except Exception as e:
            # The vector store and the embeddings client fail with many unrelated types; each means
            # "the handbook can't be read", which is the only thing the caller can act on.
            raise HandbookUnavailableError(f"{type(e).__name__}: {e}") from e
        passages = [p for p in passages if p]
        if not passages:
            log.warning(
                "No handbook passages for this plan: either no handbook is indexed for it, or the index "
                "predates plan tagging and ingest-handbook must be re-run", extra=kv(plan_id=plan_id))
        log.info("Handbook retrieval completed",
                 extra=kv(plan_id=plan_id, chunks=len(passages),
                          duration_ms=int((time.monotonic() - started) * 1000)))
        return passages
