import os
#import itertools
import logging
import time
import json
#from google import genai
from sentence_transformers import CrossEncoder
import inspect
from lib.search_utils import load_database
from lib.keyword_search import InvertedIndex
from lib.semantic_search import ChunkedSemanticSearch
from lib.search_utils import BM25_K1, BM25_B, DEFAULT_SEARCH_LIMIT, ALPHA, K_RRF, CROSS_ENCODER_NAME, LOGGING_PATH
from lib.gemini_utils import GEMINI_LLM, GEMINI_CLIENT, RERANK_WAIT_INTERVAL


class HybridSearch():
    def __init__(self):
        self.documents = load_database()
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(self.documents)
        self.document_map = self.semantic_search.build_document_map(self.documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, k1, b, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, k1, b, limit)
    
    def _semantic_search(self, query, limit):
        return self.semantic_search.search_chunks(query, limit)

    def weighted_search(self, query, alpha=ALPHA, limit=DEFAULT_SEARCH_LIMIT):
        if limit < 0:
            raise ValueError('The value provided for the maximum number of results is negative. It must be a positive integer.')
        # Retrieve a limited number of results - a factor of the base results limit
        internal_limit = 500*limit
        # Calculate BM25 keyword scores
        kw_scores = self._get_kw_results(query, internal_limit)
        # Calculate semantic scores
        sem_scores = self._get_sem_results(query, internal_limit)
        # Get hybrid scores and order them
        hybrid_scores = {id: hybrid_score(bm25_score=kw_scores.get(id), semantic_score=sem_scores.get(id), alpha=alpha) for id in sem_scores.keys()}
        ordered_hybrid_scores = self._best_hybrid_document_matches(hybrid_scores, sem_scores, kw_scores, limit)
        return ordered_hybrid_scores
    
    def rrf_search(self, query, k=K_RRF, limit=DEFAULT_SEARCH_LIMIT, mult_factor=500):
        if limit < 0:
            raise ValueError('The value provided for the maximum number of results is negative. It must be a positive integer.')
        # Retrieve a limited number of results - a factor of the base results limit
        internal_limit = mult_factor*limit
        # Calculate BM25 keyword scores and rank
        kw_scores = self._get_kw_results(query, internal_limit)
        kw_rank = get_rank_score_dict(kw_scores)
        kw_rrf_scores = self._calculate_rrf_score(kw_rank, k)
        # Calculate semantic scores and rank
        sem_scores = self._get_sem_results(query, internal_limit)
        sem_rank = get_rank_score_dict(sem_scores)
        sem_rrf_scores = self._calculate_rrf_score(sem_rank, k)
        # Calculate hybrid results and order them
        rrf_hybrid_scores = self._get_hybrid_rrf_scores(kw_rrf_scores, sem_rrf_scores)
        rrf_hybrid_scores=order_dict(rrf_hybrid_scores)

        results = []
        #counter = 0
        for id, rrf_hybrid_score in rrf_hybrid_scores.items():
            results.append({'id': id,
                            'title': self.document_map.get(id).get('title'),
                            'description': self.document_map.get(id).get('description'),
                            'BM25_rrf_rank': kw_rank.get(id),
                            'semantic_rrf_rank': sem_rank.get(id),
                            'score': rrf_hybrid_score,
            })
            #counter += 1
            #if counter == limit:
            #    break
        return results
    
    def _calculate_rrf_score(self, rank_dict, k: int | None = K_RRF):
        rrf_score = {id: calc_rrf_score(rank) for id, rank in rank_dict.items()}
        #rrf_score = {key: rrf_score(i+1, k) for i, key in enumerate(rank_dict.keys())}
        return rrf_score

    def _get_hybrid_rrf_scores(self, *args):
        """
        Args:
            *args: Variable number of dictionaries containing {id: score}
        Returns:
            A dictionary with summed scores, or None if any source is missing the ID.
        """
        # Collect all ids (keys) from score dictionaries in a set
        all_ids = set().union(*args)
        # Sum all scores for each document id, replacing any missing scores with 0
        rrf_hybrid_scores = {
            doc_id: sum(d.get(doc_id, 0) for d in args) 
            for doc_id in all_ids
            }
        return rrf_hybrid_scores
        
        #rrf_kw_scores = {key: rrf_score(i+1, k) for i, key in enumerate(kw_rank.keys())}
        
        #rrf_sem_scores = {key: rrf_score(i+1, k) for i, key in enumerate(sem_rank.keys())}
        return rrf_kw_scores, rrf_sem_scores
    
    def _get_kw_results(self, query, limit):
        kw_results = self._bm25_search(query=query, k1 = BM25_K1, b=BM25_B, limit=limit)
        kw_ids = [result[0] for result in kw_results]
        kw_scores = [result[2] for result in kw_results]
        kw_scores = normalize_command(kw_scores)
        kw_scores = dict(zip(kw_ids, kw_scores))
        return kw_scores
    
    def _get_sem_results(self, query, limit):
        sem_results = self._semantic_search(query, limit=limit)
        sem_ids = [result.get('id') for result in sem_results]
        sem_scores = [result.get('score') for result in sem_results]
        sem_scores = normalize_command(sem_scores)
        sem_scores = dict(zip(sem_ids, sem_scores))
        return sem_scores

    # Rank movies by score and provide the data, within the print limit of results
    def _best_hybrid_document_matches(self, ordered_hybrid_scores, sem_scores, kw_scores, limit: int):
        if limit < 0:
            raise ValueError('The value provided for the maximum number of results is negative. It must be a positive integer.')
        ordered_matches = order_dict(ordered_hybrid_scores, reverse=True)
        results = []
        counter = 0
        for id, score in ordered_matches.items():
            results.append({'id': id,
                            'title': self.document_map.get(id).get('title'),
                            'description': self.document_map.get(id).get('description'),
                            'score': score,
                            'BM25_score': kw_scores.get(id),
                            'semantic_score': sem_scores.get(id),
                            'metadata': self.document_map.get(id).get('metadata')})
            counter += 1
            # Exit early when results limit is reached
            if counter == limit:
                return results
        return results


#----------- Utilities -----------#
def normalize_command(values: list[float]) -> list[float] | None:
    if values is None or len(values) == 0:
        return None
    mini = min(values)
    maxi = max(values)
    if mini == maxi:
        norm_nums = [1.0] * len(values)
    else:
        norm_nums = [(arg - mini) / (maxi - mini) for arg in values]
    #for num in norm_nums:
    #    print(f"* {num:.4f}")
    return norm_nums

def calc_rrf_score(rank, k: int | None = K_RRF):
    return 1 / (k + rank)

# Using a simple dictionary {key: value}, order the dictionary according to the values. Default is highest to lowest.
def order_dict(simple_dict, reverse=True):
    return {k: v for k, v in sorted(simple_dict.items(), key = lambda item: item[1], reverse=reverse)}

# Using a simple dictionary {key: value}, replace value with the index + 1 of the dictionary item
# Use: convert ordered scores into positional rankings
def get_rank_score_dict(simple_dict):
    rank_dict = {item[0]: i+1 for i, item in enumerate(simple_dict.items())}
    return rank_dict

def weighted_search_command(query, alpha: float | None = 0.5, limit: int | None = DEFAULT_SEARCH_LIMIT):
    idx = HybridSearch()
    results = idx.weighted_search(query, alpha, limit)
    for i, entry in enumerate(results):
        print(f"{i+1}. {entry.get('title')}")
        print(f"   Hybrid Score: {entry.get('score'):.3f}")
        print(f"   BM25 Score: {entry.get('BM25_score'):.3f}, Semantic Score: {entry.get('semantic_score'):.3f}")
        print(f"   {entry.get('description')[:100]}...")
    return results[0:limit]
    

def hybrid_score(bm25_score, semantic_score, alpha:float | None = ALPHA):
    return alpha * bm25_score + (1 - alpha) * semantic_score

def rrf_search_command(query, k: int | None = K_RRF, limit: int | None = DEFAULT_SEARCH_LIMIT, enhance: str | None = None, rerank_method: str | None = None, print_rankings: bool | None = True, debug: bool | None = False, evaluate: bool | None = False):
    logger = rrf_search_logging()
    if debug:
        logger.debug(f"Original Query: {query}")
    if enhance is not None:
        query = enhance_spell(query, enhance)
        if debug:
            logger.debug(f"Original Query: {query}")

    # Initialize Hybrid search and get results
    idx = HybridSearch()
    results = idx.rrf_search(query, k, limit, mult_factor=500)
    if debug:
        print_results(results, rerank_method="None", logger=logger)
    # Rerank results
    if rerank_method == "individual":
        results = rerank_individual_method(query, results, limit)
    elif rerank_method == "batch":
        results = rerank_batch_method(query, results, limit)
    elif rerank_method == "cross_encoder":
        results = rerank_cross_method(query, results, limit)
    if debug:
        print_results(results, rerank_method, logger)

    # Limit results
    results = results[0:limit]
    if debug:
        logger.debug(f"Number of results returned (limit applied): {limit}")

    # Evaluate results by LLM
    if evaluate:
        evaluation = evaluate_results(query, results)
        print_evaluation(query, results, evaluation)
        
    # Print results
        if print_rankings:
            print_results(results, rerank_method, llm_eval = evaluation)

    return results

def rag_command(query, docs):
    prompt = f"""You are a RAG agent for Webflyx, a movie streaming service.
        Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
        Provide a comprehensive answer that addresses the user's query.

        Query: {query}

        Documents:
        {docs}

        Answer:"""
    response = llm_response(prompt)
    return(response)

def summarize_command(query, docs):
    prompt = f"""Provide information useful to the query below by synthesizing data from multiple search results in detail.

        The goal is to provide comprehensive information so that users know what their options are.
        Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

        This should be tailored to Webflyx users. Webflyx is a movie streaming service.

        Query: {query}

        Search results:
        {docs}

        Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:"""
    response = llm_response(prompt)
    return(response)

def citations_command(query, docs):
    prompt = f"""Answer the query below and give information based on the provided documents.

        The answer should be tailored to users of Webflyx, a movie streaming service.
        If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

        Query: {query}

        Documents:
        {docs}

        Instructions:
        - Provide a comprehensive answer that addresses the query
        - Cite sources in the format [1], [2], etc. when referencing information
        - If sources disagree, mention the different viewpoints
        - If the answer isn't in the provided documents, say "I don't have enough information"
        - Be direct and informative

        Answer:"""
    response = llm_response(prompt)
    return(response)

def question_command(query, docs):
    prompt = f"""Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

        Question: {query}

        Documents:
        {docs}

        Instructions:
        - Answer questions directly and concisely
        - Be casual and conversational
        - Don't be cringe or hype-y
        - Talk like a normal person would in a chat conversation

        Answer:"""
    response = llm_response(prompt)
    return(response)

def print_results(results: list[dict], rerank_method: str | None = None, logger: logging.Logger | None = None, llm_eval: list | None = None):
    output = logger.info if logger else print

    # Print results
    for i, entry in enumerate(results):
        output(f"{i+1}. {entry.get('title')}")
        #Supply reranking score
        if rerank_method == "individual":
            output(f"   Rerank Score: {entry.get('rerank_score'):.3f}/10")
        elif rerank_method == "batch":
            output(f"   Rerank Rank: {entry.get('rerank_rank')}")
        elif rerank_method == "cross_encoder":
            output(f"   Cross Encoder Score: {entry.get('cross_encoder_score')}")
        else:
            output(f"   NO RERANKING")
        #Supply LLM evaluation
        if llm_eval and len(llm_eval) == len(results):
            output(f"   LLM relevance score: {llm_eval[i]}")
        output(f"   RRF Score: {entry.get('score'):.3f}")
        output(f"   BM25 Rank: {entry.get('BM25_rrf_rank')}, Semantic Rank: {entry.get('semantic_rrf_rank')}")
        output(f"   {entry.get('description')[:100]}...")

def enhance_spell(query, enhance):
    # Add context to query if enhancement is required, otherwise return initial query
    query, is_adjusted = adjusted_queries(query, enhance)
    if is_adjusted:
        # Ask LLM for an enhanced version of the query
        enhanced_query = llm_response(query)
        print(f"Enhanced query ({enhance}): '{query}' -> '{enhanced_query}'\n")
        return enhanced_query
    else:
        # Otherwise, use query as is
        return query

def llm_response(query: str):
    client = GEMINI_CLIENT
    response = client.models.generate_content(
        model=GEMINI_LLM,
        contents=query
    )
    return response.text

def evaluate_results(query, results):
    formatted_results = [f"{i+1} - {item.get('title')}" for i, item in enumerate(results)]
    msg = f"""Rate how relevant each result is to this query on a 0-3 scale:

        Query: "{query}"

        Results:
        {chr(10).join(formatted_results)}

        Scale:
        - 3: Highly relevant
        - 2: Relevant
        - 1: Marginally relevant
        - 0: Not relevant

        Do NOT give any numbers other than 0, 1, 2, or 3.

        Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

        [2, 0, 3, 2, 0, 1]
        
        If it is not clearly specified, then the query is intended to find the best matching title in a movie database."""

    max_tries = 2
    for attempt in range(max_tries):
        # Call LLM for evaluation
        response = llm_response(msg)
        
        try:
            # Parse response as JSON (prompt asks for JSON)
            evaluation = json.loads(response.strip())
            
            # Validate type and length
            if isinstance(evaluation, list) and len(evaluation) == len(results):
                print("Evaluation succeeded!")
                return evaluation
            else:
                print(f"Attempt {attempt + 1}: Expected list of length {len(results)}, got {len(evaluation) if isinstance(evaluation, list) else 'non-list'}.")
                
        except json.JSONDecodeError:
            print(f"Attempt {attempt + 1}: Failed to decode response as JSON.")

    # If reranking fails, then return a list of Nones
    return len(results) * [None]

def print_evaluation(query, results, evaluation):
    print(f"Query: {query}")
    for i, item in enumerate(results):
        print(f"{i+1}. {item.get('title')}: {evaluation[i]}/3")

def adjusted_queries(query, enhance):
    """Adds context to a query according to the enhancement criteria supplied. Formatting is applied to ensure proper whitespaces and newlines."""
    initial_query = query
    if enhance == "spell":
        query = f"""
            Fix any spelling errors in this movie search query.

            Only correct obvious typos. Don't change correctly spelled words.

            Query: "{query}"

            If no errors, return the original query.
        """
    elif enhance == "rewrite":
        query = f"""
            Rewrite this movie search query to be more specific and searchable.

            Original: "{query}"

            Consider:
            - Common movie knowledge (famous actors, popular films)
            - Genre conventions (horror = scary, animation = cartoon)
            - Keep it concise (under 10 words)
            - It should be a google style search query that's very specific
            - Don't use boolean logic

            Examples:

            - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
            - "movie about bear in london with marmalade" -> "Paddington London marmalade"
            - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"
        """
    elif enhance == "expand":
        query = f"""
        Expand this movie search query with related terms.

        Add synonyms and related concepts that might appear in movie descriptions.
        Keep expansions relevant and focused, adding a minimal number of related terms.
        This will be appended to the original query.

        Examples:

        - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
        - "action movie with bear" -> "action thriller bear chase fight adventure"
        - "comedy with bear" -> "comedy funny bear humor lighthearted"

        Query: "{query}"
        """
    if query == initial_query:
        is_adjusted = False
    else:
        is_adjusted = True
        query = inspect.cleandoc(query) # Remove extra whitespace and newlines for better LLM processing
    return query, is_adjusted

def rerank_query_individual(query, doc):
    query = f"""
        Rate how well this movie matches the search query.

        Query: "{query}"
        Movie: {doc.get("title", "")} - {doc.get("description", "")[:250]}...

        Consider:
        - Direct relevance to query
        - User intent (what they're looking for)
        - Content appropriateness

        Rate 0-10 (10 = perfect match). Decimal results are allowed.
        Give me ONLY the number in your response, no other text or explanation.

        Score:
    """
    query = inspect.cleandoc(query) # Remove extra whitespace and newlines for better LLM processing
    return query

def rerank_query_batch(query, doc_list_str):
    query = f"""
        Rank these movies by relevance to the search query.
        Query: "{query}"

        Movies (each entry is on new line in format ID: integer - TITLE: string - DESCRIPTION: string):
        {doc_list_str}

        Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else. Return the JSON array only. Do not include Markdown formatting or backticks. For example:

        [75, 12, 34, 2, 1]
        """
    query = inspect.cleandoc(query) # Remove extra whitespace and newlines for better LLM processing
    return query
    

def rerank_individual_method(query, results, limit, mult=5):
    # Reorder results, taking multiple times the requested limit to give enough samples to reorder
    results = results[0:int(mult*limit)]
    # For each item in results list, create dictionary {index: rerank_score}
    rerank_scores = {}
    for i, doc in enumerate(results):
        query_for_rerank = rerank_query_individual(query, doc)
        rerank_scores[i] = llm_response(query_for_rerank)
        time.sleep(RERANK_WAIT_INTERVAL)
    # Add rerank scores to the results
    for i, score in rerank_scores.items():
        results[i]["rerank_score"] = float(score)
    # Reorder the rerank_scores dictionary so that highest scores come first
    ordered_scores = order_dict(rerank_scores)
    # Reorder the results list to match ordered_scores
    reordered_results = [results[i] for i in list(ordered_scores)[0:limit]]
    return reordered_results

def rerank_batch_method(query, results, limit, mult=5):
    # Reorder results, taking multiple times the requested limit to give enough samples to reorder
    results = results[0:int(mult*limit)]
    results_ids = {doc.get('id'): doc for doc in results}
    # For each item in results list, create dictionary {index: rerank_score}
    rerank_scores = {}
    # Convert results to a string of LLM processing
    doc_list = [f"ID: {doc.get('id')} - TITLE: {doc.get('title')} - DESCRIPTION: {doc.get('description')[0:250]}..." for doc in results]
    doc_list_str = '\n'.join(doc_list)
    # Call LLM with batch query
    query_for_rerank = rerank_query_batch(query, doc_list_str) # generate query
    rerank_scores = llm_response(query_for_rerank) # Call LLM
    rerank_scores = rerank_scores.replace("```", "").replace("json", "").strip() # Strip typical excess formatting
    rerank_scores = json.loads(rerank_scores) # Convert to python list
    # Reorder the results
    reordered_results = [results_ids.get(id) for id in rerank_scores]
    # Add rerank scores to the results
    for i in range(len(reordered_results)):
        reordered_results[i]["rerank_rank"] = i + 1
    return reordered_results

def rerank_cross_method(query, results, limit, mult=5):
    # Reorder results, taking multiple times the requested limit to give enough samples to reorder
    results = results[0:int(mult*limit)]
    results_ids = {doc.get('id'): doc for doc in results}
    pairs = [[query, f"{doc.get('title', '')} - {doc.get('description', '')}"] for doc in results]
    cross_encoder = CrossEncoder(CROSS_ENCODER_NAME)
    rerank_scores = cross_encoder.predict(pairs)
    # Add cross encoder score to each entry
    for i, score in enumerate(rerank_scores):
        results[i]["cross_encoder_score"] = score
    # Order the results by cross referencing indices
    dict_index_scores = {index: score for index, score in enumerate(rerank_scores)} # index of document within results list and its score
    dict_index_scores = order_dict(dict_index_scores) # reordering according to score
    reordered_results = [results[i] for i in list(dict_index_scores)] # cross-referencing with results list
    return reordered_results

def results_short(results):
    return [{'rank': i+1, 'id': item.get('id'), 'title': item.get('title')} for i, item in enumerate(results)]

def rrf_search_logging():
    #Make parent directory if missing:
    LOGGING_PATH.mkdir(parents=True, exist_ok=True)

    #Write log file, silencing third-party libraries
    logfile = LOGGING_PATH / "rrf_search_log_last_run"
    logging.basicConfig(filename=logfile,
        filemode='w',
        level=logging.WARNING,
        force=True)

    #Create targetted logger for rrf_search
    logger = logging.getLogger("rrf_search")
    logger.setLevel(logging.DEBUG)

    print(f"Logfile saved at path: {logfile}")
    return logger