"""A small client for Chroma's v2 REST API, with an explicit timeout on every call, and the handbook
store on top of it."""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping, Sequence
from typing import Any, Protocol
from urllib.parse import quote

import httpx

from myhealthinsure.log import kv

log = logging.getLogger(__name__)


class Embeddings(Protocol):
    """What the store needs from an embedding model (LangChain's Embeddings has both)."""

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class ChromaApi:
    """``timeout`` (seconds) bounds connecting and each request."""

    def __init__(self, base_url: str, timeout: float, transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport)

    @staticmethod
    def _collections(tenant: str, database: str) -> str:
        return f"/api/v2/tenants/{quote(tenant, safe='')}/databases/{quote(database, safe='')}/collections"

    def get_collection(self, tenant: str, database: str, name: str) -> dict[str, Any] | None:
        """The collection named ``name``, or None when it doesn't exist."""
        response = self._http.get(f"{self._collections(tenant, database)}/{quote(name, safe='')}")
        if _missing(response):
            return None
        response.raise_for_status()
        return dict(response.json())

    def create_collection(self, tenant: str, database: str, name: str) -> dict[str, Any]:
        response = self._http.post(self._collections(tenant, database), json={"name": name, "get_or_create": False})
        response.raise_for_status()
        return dict(response.json())

    def delete_collection(self, tenant: str, database: str, name: str) -> None:
        response = self._http.delete(f"{self._collections(tenant, database)}/{quote(name, safe='')}")
        if not _missing(response):
            response.raise_for_status()

    def add(self, tenant: str, database: str, collection_id: str, ids: Sequence[str],
            embeddings: Sequence[Sequence[float]], documents: Sequence[str],
            metadatas: Sequence[Mapping[str, Any]]) -> None:
        response = self._http.post(
            f"{self._collections(tenant, database)}/{collection_id}/add",
            json={"ids": list(ids), "embeddings": [list(e) for e in embeddings],
                  "documents": list(documents), "metadatas": [dict(m) for m in metadatas]},
        )
        response.raise_for_status()

    def query(self, tenant: str, database: str, collection_id: str, embedding: Sequence[float],
              n_results: int, where: Mapping[str, Any] | None) -> list[str]:
        """The documents nearest ``embedding``, nearest first."""
        body: dict[str, Any] = {"query_embeddings": [list(embedding)], "n_results": n_results,
                                "include": ["documents", "metadatas", "distances"]}
        if where:
            body["where"] = dict(where)
        response = self._http.post(f"{self._collections(tenant, database)}/{collection_id}/query", json=body)
        response.raise_for_status()
        documents = response.json().get("documents") or [[]]
        return [doc for doc in (documents[0] or []) if isinstance(doc, str)]

    def close(self) -> None:
        self._http.close()


def _missing(response: httpx.Response) -> bool:
    """Chroma answers 404 for a missing collection; older versions answered 400/500 saying so."""
    if response.status_code == 404:
        return True
    return response.is_error and "does not exist" in response.text.lower()


class HandbookVectorStore(Protocol):
    def similarity_search(self, query: str, k: int, where: Mapping[str, Any] | None) -> list[str]: ...


class ChromaHandbookStore:
    """One opened collection: queries are embedded with ``embeddings``, the model the index was built
    with."""

    def __init__(self, api: ChromaApi, embeddings: Embeddings, tenant: str, database: str,
                 collection_id: str) -> None:
        self._api, self._embeddings = api, embeddings
        self._tenant, self._database, self._collection_id = tenant, database, collection_id

    def similarity_search(self, query: str, k: int, where: Mapping[str, Any] | None) -> list[str]:
        return self._api.query(self._tenant, self._database, self._collection_id,
                               self._embeddings.embed_query(query), k, where)

    def add(self, ids: Sequence[str], texts: Sequence[str], metadatas: Sequence[Mapping[str, Any]]) -> None:
        embeddings = self._embeddings.embed_documents(list(texts))
        self._api.add(self._tenant, self._database, self._collection_id, ids, embeddings, texts, metadatas)


class ChromaHandbookIndex:
    """Opens the handbook collection on first use rather than at startup, so the API starts even when
    Chroma or the index isn't there yet. A missing collection means "no index": None."""

    def __init__(self, api: ChromaApi, embeddings: Embeddings, tenant: str, database: str, collection: str) -> None:
        self._api, self._embeddings = api, embeddings
        self._tenant, self._database, self._collection = tenant, database, collection
        self._store: ChromaHandbookStore | None = None
        self._lock = threading.Lock()

    def __call__(self) -> ChromaHandbookStore | None:
        if self._store is not None:
            return self._store
        with self._lock:
            if self._store is None:
                found = self._api.get_collection(self._tenant, self._database, self._collection)
                if found is None:
                    log.warning("Handbook index missing", extra=kv(collection=self._collection))
                    return None
                self._store = ChromaHandbookStore(
                    self._api, self._embeddings, self._tenant, self._database, str(found["id"]))
            return self._store
