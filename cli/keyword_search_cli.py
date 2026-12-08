#!/usr/bin/env python3

import argparse
from lib.keyword_search import search_command, InvertedIndex, build_command, tf_command, idf_command, tfidf_command, bm25_idf_command, bm25_tf_command, bm25search_command
from lib.search_utils import BM25_K1, BM25_B, DEFAULT_SEARCH_LIMIT

def main() -> None:
    parser = argparse.ArgumentParser(prog="keyword_search_cli.py",
                                     description="Build the search index, inspect term/document statistics, and run keyword or BM25 searches.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=f"""\
examples:
  NOTE: optional variables have a double dash "--" before the flag

  # Build the index (titles + descriptions, or --title_only / --no-title_only)
  python3 keyword_search_cli.py build
  python3 keyword_search_cli.py build --title_only

  # Run basic unranked keyword search or scored BM25 search
  python3 keyword_search_cli.py search "space adventure"
  python3 keyword_search_cli.py bm25search "space adventure" {BM25_K1} {BM25_B}

  # Inspect TF, IDF, TF-IDF, and BM25 term statistics
  python3 keyword_search_cli.py tf 42 galaxy
  python3 keyword_search_cli.py idf galaxy
  python3 keyword_search_cli.py tfidf 42 galaxy
  python3 keyword_search_cli.py bm25idf galaxy
  python3 keyword_search_cli.py bm25tf 42 galaxy {BM25_K1} {BM25_B} {DEFAULT_SEARCH_LIMIT}
""")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    # BM25 Score parser
    bm25search_parser = subparsers.add_parser("bm25search", help="Search documents using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument("k1", type=float, nargs='?', default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25search_parser.add_argument("b", type=float, nargs='?', default=BM25_B, help='Tunable BM25 b parameter')
    # Basic search parser
    search_parser = subparsers.add_parser("search", help="Search documents using simple term identification (ordered by document number - not scored)")
    search_parser.add_argument("query", type=str, help="Search query")
    # Build parser
    build_parser = subparsers.add_parser("build", help="Build index from database.")
    build_parser.add_argument('--title_only', action=argparse.BooleanOptionalAction, default=False, help='Build index using only the title, otherwise build with title AND description')
    # Term Frequency parser
    tf_parser = subparsers.add_parser("tf", help="Retrieve a term frequency for a specific document")
    tf_parser.add_argument("doc_id", type=int, help="document id for the document")
    tf_parser.add_argument("term", type=str, help="word or term")
    # Inverse Document Frequency parser
    idf_parser = subparsers.add_parser("idf", help="Calculate inverse document frequency for a term")
    idf_parser.add_argument("term", type=str, help="word or term")
    # TF-IDF parser
    tfidf_parser = subparsers.add_parser("tfidf", help="Retrieve a tf-idf score for a specific document")
    tfidf_parser.add_argument("doc_id", type=int, help="document id for the document")
    tfidf_parser.add_argument("term", type=str, help="word or term")
    # BM25 IDF parser
    bm25_idf_parser = subparsers.add_parser('bm25idf', help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")
    # BM25 TF parser
    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given document ID and term")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs='?', default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs='?', default=BM25_B, help='Tunable BM25 b parameter')
    bm25_tf_parser.add_argument("limit", type=float, nargs='?', default=DEFAULT_SEARCH_LIMIT, help='Maximum number of search results to provide.')
    
    args = parser.parse_args()

    match args.command:
        case "build":
            if args.title_only:
                print("Building index with TITLES ONLY...")
            else:
                print("Building index with titles AND description...")
            # Build search index
            build_command(args.title_only)
        case "tf":
            # return number of occurences of the term
            tf_command(args.doc_id, args.term)
        case "idf":
            # Calculate inverse document frequency
            idf_command(args.term)
        case "tfidf":
            # Calculate the TF-IDF score
            tfidf_command(args.doc_id, args.term)
        case "bm25idf":
            bm25_idf_command(args.term)
        case "bm25tf":
            bm25_tf_command(args.doc_id, args.term, k1=args.k1, b=args.b, limit=args.limit)
        case "search":
            print("Searching for:", args.query)
            # Keyword search results (limit of 5 by default)
            results = search_command(args.query)
            if len(results) > 0:
                for i, title in enumerate(results):
                    print(f"{i+1}. " + title)
            else:
                print("No matches found.")
        case "bm25search":
            print("Searching for:", args.query)
            results = bm25search_command(args.query, k1=args.k1, b=args.b)
            if len(results) > 0:
                for item in results:
                    print(f"({item[0]}) {item[1]} - Score: {'{0:.2f}'.format(item[2])}")
            else:
                print("No matches found.")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
