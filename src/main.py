"""
CLI entry points: ingest and query.

Usage:
    uv run python -m src.main ingest --data-dir ./data
    uv run python -m src.main query "What is the contract duration?"
"""
from __future__ import annotations

import argparse

from loguru import logger

from src.ingestion import build_index
from src.query_engine import build_query_engine


def cmd_ingest(args: argparse.Namespace) -> None:
    logger.info(f"Starting ingestion from: {args.data_dir}")
    build_index(args.data_dir)


def cmd_query(args: argparse.Namespace) -> None:
    engine = build_query_engine()
    response = engine.query(args.question)
    print("\n" + "=" * 60)
    print(response)
    print("=" * 60 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="High-Precision RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest documents into Qdrant")
    p_ingest.add_argument("--data-dir", default="./data", help="Folder with documents")
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Query the RAG pipeline")
    p_query.add_argument("question", help="Natural language question")
    p_query.set_defaults(func=cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
