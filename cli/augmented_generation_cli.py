import argparse
from lib.search_utils import DEFAULT_SEARCH_LIMIT, K_RRF
from lib.hybrid_search import rrf_search_command, rag_command, summarize_command, citations_command, question_command

def main() -> None:
    parser = argparse.ArgumentParser(prog="augmented_generation_cli.py",
                                     description="Retrieve relevant documents via RRF hybrid search and generate answers, summaries, citations, or direct responses.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=f"""\
examples:
  NOTE: optional variables have a double dash "--" before the flag
  
  # Generate a RAG answer from retrieved documents
  python3 augmented_generation_cli.py rag "time dilation near black holes" --limit {DEFAULT_SEARCH_LIMIT}

  # Summarize retrieved documents with query expansion and reranking
  python3 augmented_generation_cli.py summarize "time dilation near black holes" --enhance expand --rerank-method cross_encoder

  # Generate a response with inline/source citations
  python3 augmented_generation_cli.py citations "time dilation near black holes" --k {K_RRF} --evaluate

  # Answer a direct question grounded in retrieved documents
  python3 augmented_generation_cli.py question "What causes time dilation near a black hole?"
""")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser("rag", help="Perform RAG (search + generate answer)")
    rag_parser.add_argument("query", type=str, help="Search query for RAG")
    rag_parser.add_argument("--k", default=K_RRF, type=int, help="Weighting factor between 0 and infinity. With 0, giving maximal separation of top result and high values smoothing out results.")
    rag_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of results to return")
    rag_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], default=None, help="Query enhancement method")
    rag_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], default=None, help="Rerank method calling more powerful LLM to rerank top rrf search results.")
    rag_parser.add_argument("--evaluate", action=argparse.BooleanOptionalAction, default=False, help="Calls an LLM to evaluate relevance of results.")

    summarize_parser = subparsers.add_parser("summarize", help="Perform RAG (search + generate answer)")
    summarize_parser.add_argument("query", type=str, help="Search query for RAG")
    summarize_parser.add_argument("--k", default=K_RRF, type=int, help="Weighting factor between 0 and infinity. With 0, giving maximal separation of top result and high values smoothing out results.")
    summarize_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of results to return")
    summarize_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], default=None, help="Query enhancement method")
    summarize_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], default=None, help="Rerank method calling more powerful LLM to rerank top rrf search results.")
    summarize_parser.add_argument("--evaluate", action=argparse.BooleanOptionalAction, default=False, help="Calls an LLM to evaluate relevance of results.")

    citations_parser = subparsers.add_parser("citations", help="Perform RAG (search + generate answer)")
    citations_parser.add_argument("query", type=str, help="Search query for RAG")
    citations_parser.add_argument("--k", default=K_RRF, type=int, help="Weighting factor between 0 and infinity. With 0, giving maximal separation of top result and high values smoothing out results.")
    citations_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of results to return")
    citations_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], default=None, help="Query enhancement method")
    citations_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], default=None, help="Rerank method calling more powerful LLM to rerank top rrf search results.")
    citations_parser.add_argument("--evaluate", action=argparse.BooleanOptionalAction, default=False, help="Calls an LLM to evaluate relevance of results.")

    question_parser = subparsers.add_parser("question", help="Perform RAG (search + generate answer)")
    question_parser.add_argument("query", type=str, help="Search query for RAG")
    question_parser.add_argument("--k", default=K_RRF, type=int, help="Weighting factor between 0 and infinity. With 0, giving maximal separation of top result and high values smoothing out results.")
    question_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of results to return")
    question_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], default=None, help="Query enhancement method")
    question_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], default=None, help="Rerank method calling more powerful LLM to rerank top rrf search results.")
    question_parser.add_argument("--evaluate", action=argparse.BooleanOptionalAction, default=False, help="Calls an LLM to evaluate relevance of results.")

    args = parser.parse_args()

    match args.command:
        case "rag":
            # Get rrf search results to feed to RAG
            docs = rrf_search_command(query=args.query, k=args.k, limit=args.limit, enhance=args.enhance, rerank_method=args.rerank_method, evaluate=args.evaluate)
            # Send to a LLM as context
            response = rag_command(args.query, docs)
            # Print best results and RAG response
            print_rag_with_results(docs, response)
        case "summarize":
            # Get rrf search results to feed to RAG
            docs = rrf_search_command(query=args.query, k=args.k, limit=args.limit, enhance=args.enhance, rerank_method=args.rerank_method, evaluate=args.evaluate)
            # Send to a LLM as context
            response = summarize_command(args.query, docs)
            # Print best results and RAG response
            print_summary_with_results(docs, response)
        case "citations":
            # Get rrf search results to feed to RAG
            docs = rrf_search_command(query=args.query, k=args.k, limit=args.limit, enhance=args.enhance, rerank_method=args.rerank_method, evaluate=args.evaluate)
            # Send to a LLM as context
            response = citations_command(args.query, docs)
            # Print best results and RAG response
            print_summary_with_results(docs, response)
        case "question":
            # Get rrf search results to feed to RAG
            docs = rrf_search_command(query=args.query, k=args.k, limit=args.limit, enhance=args.enhance, rerank_method=args.rerank_method, evaluate=args.evaluate)
            # Send to a LLM as context
            response = question_command(args.query, docs)
            # Print best results and RAG response
            print_summary_with_results(docs, response)
        case _:
            parser.print_help()

def print_rag_with_results(docs, response):
    print("Search Results:")
    for item in docs:
        print(f"- {item.get('title')}")
    print("f\nRAG Response:")
    print(response)

def print_summary_with_results(docs, response):
    print("Search Results:")
    for item in docs:
        print(f"- {item.get('title')}")
    print("\nLLM Summary:")
    print(response)

if __name__ == "__main__":
    main()