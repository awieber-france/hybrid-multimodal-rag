import argparse
import json
from lib.search_utils import GOLDEN_DATASET_PATH, K_RRF
from lib.hybrid_search import rrf_search_command



def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluation_cli.py",
                                     description="Evaluate RRF search results against the golden dataset using Precision@k, Recall@k, and F1.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=f"""\

examples:
  NOTE: optional variables have a double dash "--" before the flag

  # Evaluate top-5 results per test case (default)
  python3 evaluation_cli.py

  # Evaluate top-10 results per test case
  python3 evaluation_cli.py --limit 10

dataset:
  Reads test cases ("query" and "relevant_docs") from {GOLDEN_DATASET_PATH}.
""")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)"
    )

    args = parser.parse_args()
    limit = args.limit

    with open(GOLDEN_DATASET_PATH) as f:
        golden_data = json.load(f)
    all_results = []
    for test_case in golden_data.get("test_cases"):
        query = test_case.get("query")
        relevant_docs = test_case.get("relevant_docs")
        if query is None or len(query) == 0:
            raise ValueError("Query is empty of missing in test case.")
        if relevant_docs is None or len(relevant_docs) == 0:
            raise ValueError("Query is empty of missing in test case.")
        # Run RFF Query
        results = rrf_search_command(query=query, k=K_RRF, limit=limit, print_rankings=False)
        results = [item.get('title') for item in results] # Simplify to just titles
        # Calculate scores for results
        precision, recall, F1 = score_calc(results, relevant_docs, k=limit)
        all_results.append(F1)
        # Print results
        print_results(results, relevant_docs, limit, query, precision, recall, F1)
    print(all_results)
    print(sum(all_results)/len(all_results))

def score_calc(results, relevant_docs, k):
    # Calculate Precision of query
    nb_common = len(set(relevant_docs) & set(results)) #intersection of two lists
    precision = round(nb_common / k, 4)
    recall = round(nb_common / len(relevant_docs), 4)
    try:
        F1 = round(2 * (precision * recall) / (precision + recall), 4)
    except:
        F1 = 0 #F1 calc fails on div by 0, set F1 to zero in this case
    return precision, recall, F1

def print_results(results, relevant_docs, limit, query, precision, recall, F1):
    # Print results
    print(f'k={limit}')
    print(f'- Query: {query}')
    print(f'  - Precision@{limit}: {"{0:.4f}".format(precision)}')
    print(f'  - Recall@{limit}: {"{0:.4f}".format(recall)}')
    print(f'  - Retrieved: {", ".join(results)}')
    print(f'  - Relevant: {", ".join(relevant_docs)}')
    print(f'  - F1 Score: {"{0:.4f}".format(F1)}')

if __name__ == "__main__":
    main()