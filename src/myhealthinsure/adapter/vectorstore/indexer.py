"""Builds the handbook (vector) index from a Summary of Benefits and Coverage PDF."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path

from langchain_text_splitters import TokenTextSplitter
from pypdf import PdfReader

from myhealthinsure.adapter.neo4j import ontology
from myhealthinsure.adapter.vectorstore import metadata
from myhealthinsure.adapter.vectorstore.chroma import ChromaApi, ChromaHandbookStore, Embeddings
from myhealthinsure.adapter.vectorstore.metadata import Chunk
from myhealthinsure.log import kv

log = logging.getLogger(__name__)

EMBED_BATCH = 64

SOURCE_PLAN_NAME = re.compile(r"Connect\s+Silver\s+3250/4900(?:\s+Indiv\s+Medical/Rx\s+Deductible)?")
"""The plan's name in the handbook PDF (Cigna's Summary of Benefits and Coverage), also when the PDF
wraps it over lines. Chunks name the plan they are tagged with instead (named_for_plan), so
handbook answers name the same plan as graph answers."""

SOURCE_INSURER_NAME = re.compile(r"\bCigna\b")
"""The insurer's brand wherever the handbook PDF names it. Chunks say ontology.INSURER_NAME instead. Its web
and email addresses (www.cigna.com, @CignaHealthcare.com) don't match, so they still work."""

SOURCE_PLAN_TYPE = re.compile(r"(Plan\s+Type:\s*)EPO\b")
"""The plan type the handbook PDF states ("Plan Type: EPO"). Chunks state the type of the plan they
are tagged with instead (ontology.PLAN_TYPES)."""


def named_for_plan(pages: list[Chunk], plan_id: str) -> list[Chunk]:
    """``pages`` giving the name of plan ``plan_id`` (ontology.PLAN_NAMES) in place of the PDF's plan
    name (SOURCE_PLAN_NAME), and its type (ontology.PLAN_TYPES) in place of the PDF's
    (SOURCE_PLAN_TYPE), and ontology.INSURER_NAME in place of the insurer's (SOURCE_INSURER_NAME). Done before
    splitting, so a chunk boundary can't cut any of them in two."""
    name = ontology.plan_name(plan_id)
    plan_type = ontology.plan_type(plan_id)
    renamed = []
    for page in pages:
        text, count = SOURCE_PLAN_NAME.subn(name, page.text)
        text, rebranded = SOURCE_INSURER_NAME.subn(ontology.INSURER_NAME, text)
        count += rebranded
        if plan_type:
            text, typed = SOURCE_PLAN_TYPE.subn(lambda m: m.group(1) + plan_type, text)
            count += typed
        renamed.append(Chunk(text, page.metadata) if count else page)
    return renamed


def read_pages(pdf_path: Path) -> list[Chunk]:
    """One chunk per page, with its page number and file name."""
    reader = PdfReader(str(pdf_path))
    return [
        Chunk(page.extract_text() or "", {"page_number": number, "file_name": pdf_path.name})
        for number, page in enumerate(reader.pages, start=1)
    ]


def split(pages: list[Chunk], chunk_size_tokens: int) -> list[Chunk]:
    splitter = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=chunk_size_tokens, chunk_overlap=0)
    return [
        Chunk(piece.strip(), page.metadata)
        for page in pages
        for piece in splitter.split_text(page.text)
        if piece.strip()
    ]


def rebuild(pdf_path: Path, plan_id: str, api: ChromaApi, tenant: str, database: str, collection: str,
            embeddings: Embeddings, chunk_size_tokens: int) -> int:
    """Destructively rebuild ``collection`` from the handbook of seeded plan ``plan_id``, tagging each
    chunk with the graph's metadata; the number of chunks indexed.

    Raises ValueError if ``plan_id`` is not seeded; the old index is then kept.
    """
    log.info("Parsing handbook PDF", extra=kv(pdf_path=str(pdf_path)))
    chunks = metadata.tag(split(named_for_plan(read_pages(pdf_path), plan_id), chunk_size_tokens), plan_id)

    if api.get_collection(tenant, database, collection) is not None:
        log.info("Removing old handbook index", extra=kv(collection=collection))
        api.delete_collection(tenant, database, collection)
    created = api.create_collection(tenant, database, collection)
    store = ChromaHandbookStore(api, embeddings, tenant, database, str(created["id"]))
    log.info("Embedding handbook chunks", extra=kv(chunks=len(chunks), plan_id=plan_id))
    for start in range(0, len(chunks), EMBED_BATCH):
        batch = chunks[start:start + EMBED_BATCH]
        store.add([str(uuid.uuid4()) for _ in batch], [c.text for c in batch], [c.metadata for c in batch])
    return len(chunks)
