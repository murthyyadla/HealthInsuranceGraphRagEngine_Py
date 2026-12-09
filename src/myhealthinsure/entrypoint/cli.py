"""Starts the REST API, or runs one maintenance command and exits:

    myhealthinsure                                   # REST API on :8000 (also: serve)
    myhealthinsure seed-graph                        # wipe Neo4j and seed the ontology
    myhealthinsure ingest-handbook                   # rebuild the handbook index (OpenAI calls)
    myhealthinsure draw-graph [--png] [--output F]   # write the flow diagram

Commands start only the clients they use, so e.g. seeding needs no OpenAI key and drawing needs nothing.
"""

from __future__ import annotations

import argparse
import base64
import logging
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import httpx

from myhealthinsure.config import Settings
from myhealthinsure.domain.models import ClinicalTerms
from myhealthinsure.domain.ports import CoverageLanguageModel, GraphRecord, GraphStore, HandbookRetriever
from myhealthinsure.entrypoint.logging_config import configure_logging
from myhealthinsure.log import kv
from myhealthinsure.service.agent import coverage_graph
from myhealthinsure.service.coverage_inquiry import CoverageInquiryService

log = logging.getLogger("myhealthinsure.cli")

RENDER_TIMEOUT_SECONDS = 30.0


class _Unused(CoverageLanguageModel, GraphStore, HandbookRetriever):
    """Stands in for every port: drawing the graph never calls them."""

    def extract_terms(self, question: str) -> ClinicalTerms:
        return ClinicalTerms.none()

    def answer_from_graph(self, question: str, records: Sequence[GraphRecord]) -> str | None:
        return None

    def answer_from_handbook(self, question: str, handbook_context: str) -> str:
        return ""

    def find_coverage(self, plan_id: str, terms: Sequence[str], plan_years: Sequence[int]) -> list[GraphRecord]:
        return []

    def coverage_query(self) -> str:
        return ""

    def retrieve(self, plan_id: str, query: str) -> list[str]:
        return []


def mermaid() -> str:
    """The coverage flow's topology as Mermaid text, the nodes that pause for the member's reply
    (interrupt(), which the graph's own drawing doesn't show) marked "paused"."""
    unused = _Unused()
    diagram = CoverageInquiryService.build(unused, unused, unused).flow.get_graph().draw_mermaid()
    marks = "".join(f"\tclass {node} paused;\n" for node in coverage_graph.PAUSES)
    return diagram + "\tclassDef paused fill:#fde68a,stroke:#b45309;\n" + marks


def _render_png(diagram: str) -> bytes | None:
    """Renders through the mermaid.ink web service, so it needs network access."""
    encoded = base64.urlsafe_b64encode(diagram.encode()).decode("ascii")
    response = httpx.get(f"https://mermaid.ink/img/{encoded}?type=png", timeout=RENDER_TIMEOUT_SECONDS)
    if response.status_code != 200:
        log.error("mermaid.ink render failed", extra=kv(status=response.status_code))
        return None
    return response.content


def draw_graph(png: bool, output: str | None) -> int:
    diagram = mermaid()
    if png:
        target = Path(output or "myhealthinsure_langgraph_map.png")
        try:
            image = _render_png(diagram)
        except httpx.HTTPError as e:
            log.error("mermaid.ink render failed", extra=kv(error=type(e).__name__))
            return 1
        if image is None:
            return 1
        target.write_bytes(image)
    else:
        target = Path(output or "myhealthinsure_architecture.txt")
        target.write_text(diagram)
    log.info("Saved pipeline diagram", extra=kv(path=str(target.resolve())))
    return 0


def seed_graph(settings: Settings) -> int:
    from neo4j.exceptions import DriverError, Neo4jError

    from myhealthinsure.adapter.neo4j import drivers, seeder

    log.info("Connecting to Neo4j", extra=kv(uri=settings.neo4j_uri))
    try:
        with drivers.connect(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password,
                             settings.neo4j_connection_timeout) as driver:
            seeder.seed(driver, settings.neo4j_query_timeout, datetime.now().year)
    except (Neo4jError, DriverError):
        log.error("Failed to seed the graph", exc_info=True, extra=kv(uri=settings.neo4j_uri))
        return 1
    log.info("Graph ontology seeded")
    return 0


def ingest_handbook(settings: Settings) -> int:
    from myhealthinsure.adapter.vectorstore import indexer
    from myhealthinsure.adapter.vectorstore.chroma import ChromaApi
    from myhealthinsure.entrypoint.wiring import embeddings

    pdf = Path(settings.handbook_pdf_path)
    if not pdf.is_file():
        log.error("Handbook PDF not found: download a Summary of Benefits and Coverage (SBC) PDF and save it "
                  "at this path, or set HANDBOOK_PDF_PATH", extra=kv(pdf_path=str(pdf.resolve())))
        return 1
    api = ChromaApi(settings.chroma_url, settings.chroma_timeout)
    try:
        chunks = indexer.rebuild(pdf, settings.handbook_plan_id, api, settings.chroma_tenant,
                                 settings.chroma_database, settings.chroma_collection, embeddings(settings),
                                 settings.handbook_chunk_size_tokens)
    except httpx.HTTPError:
        log.error("Failed to rebuild the handbook index", exc_info=True, extra=kv(chroma_url=settings.chroma_url))
        return 1
    except ValueError as e:
        log.error("Handbook plan is not seeded: set HANDBOOK_PLAN_ID to the plan this PDF describes",
                  extra=kv(plan_id=settings.handbook_plan_id, reason=str(e)))
        return 1
    finally:
        api.close()
    log.info("Handbook index rebuilt", extra=kv(chunks=chunks))
    return 0


def serve(settings: Settings) -> int:
    import uvicorn

    from myhealthinsure.entrypoint.tracing import configure_tracing
    from myhealthinsure.entrypoint.wiring import build_app

    configure_tracing(settings)
    uvicorn.run(build_app(settings), host="0.0.0.0", port=settings.port, log_config=None)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="myhealthinsure", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="REST API (the default)")
    commands.add_parser("seed-graph", help="DETACH DELETE everything, then seed the ontology")
    commands.add_parser("ingest-handbook", help="rebuild the Chroma collection from HANDBOOK_PDF_PATH")
    draw = commands.add_parser("draw-graph", help="write the flow as Mermaid (PNG via mermaid.ink)")
    draw.add_argument("--png", action="store_true")
    draw.add_argument("--output")
    args = parser.parse_args(argv)

    settings = Settings()
    configure_logging(settings.log_level)
    if args.command == "seed-graph":
        return seed_graph(settings)
    if args.command == "ingest-handbook":
        return ingest_handbook(settings)
    if args.command == "draw-graph":
        return draw_graph(args.png, args.output)
    return serve(settings)
