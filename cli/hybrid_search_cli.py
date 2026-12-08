import argparse
from lib.hybrid_search import normalize_command, weighted_search_command, rrf_search_command
from lib.search_utils import (
    DEFAULT_SEARCH_LIMIT,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    DEFAULT_MAX_CHUNK_SIZE,
    DEFAULT_SEMANTIC_OVERLAP,
    ALPHA,
    K_RRF,
    )

def main() -> None:
    parser = argparse.ArgumentParser(prog="hybrid_search_cli.py",
                                     description="Normalize score lists and run weighted or Reciprocal Rank Fusion (RRF) hybrid searches.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=f"""\
examples:
  NOTE: optional variables have a double dash "--" before the flag

  # Normalize a space-separated list of numbers
  python3 hybrid_search_cli.py normalize 0.12 0.85 1.40

  # Run weighted hybrid search (0 = semantic only, 1 = keyword only)
  python3 hybrid_search_cli.py weighted-search "time travel paradox" --alpha {ALPHA} --limit {DEFAULT_SEARCH_LIMIT}

  # Run RRF search with query enhancement, reranking, evaluation, and debug logging - using default and optional variables
  python3 hybrid_search_cli.py rrf-search "time travel paradox" --k {K_RRF} --limit {DEFAULT_SEARCH_LIMIT} --enhance rewrite --rerank-method cross_encoder --evaluate --debug
""")
    subparsers =parser.add_subparsers(dest="command", help="Available commands")
    # Normalization parser
    normalize_parser = subparsers.add_parser("normalize", help="Normalizes numbers supplied. Takes indefinite number of entries. Each entry must be separated by a space.")
    normalize_parser.add_argument("values", nargs="+", type=float, help="List of numbers to normalize")
    # Weighted search parser
    weighted_search_parser = subparsers.add_parser("weighted-search", help="Search using a weighted average of keyword and semantic results.")
    weighted_search_parser.add_argument("query", type=str, help="Search query text")
    weighted_search_parser.add_argument("--alpha", type=float, default=ALPHA, help="Weighting factor between 0 and 1. With 1, only keyword scores are provided. With 0, only semantic results are provided.")
    weighted_search_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of results to return")
    # RFF search parser
    rrf_search_parser = subparsers.add_parser("rrf-search", help="Search using reciprocal rank fusion scoring.")
    rrf_search_parser.add_argument("query", type=str, help="Search query text")
    rrf_search_parser.add_argument("--k", default=K_RRF, type=int, help="Weighting factor between 0 and infinity. With 0, giving maximal separation of top result and high values smoothing out results.")
    rrf_search_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of results to return")
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], default=None, help="Query enhancement method")
    rrf_search_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], default=None, help="Rerank method calling more powerful LLM to rerank top rrf search results.")
    rrf_search_parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=False, help="Activate logging to help with debugging.")
    rrf_search_parser.add_argument("--evaluate", action=argparse.BooleanOptionalAction, default=False, help="Calls an LLM to evaluate relevance of results.")


    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalize_command(args.values)
        case "weighted-search":
            weighted_search_command(args.query, args.alpha, args.limit)
        case "rrf-search":
            rrf_search_command(query=args.query, k=args.k, limit=args.limit, enhance=args.enhance, rerank_method=args.rerank_method, debug = args.debug, evaluate=args.evaluate)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()