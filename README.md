# Hybrid & Multimodal Movie Search

<!-- Multimodal search is still being tested. -->

## Introduction

This project is a local retrieval and retrieval-augmented generation toolkit for a database of roughly 5,000 movies. Its primary search experience is **hybrid search**: it combines full-text BM25 keyword ranking with semantic ranking based on sentence-transformer embeddings, then can fuse both result lists with reciprocal rank fusion (RRF). The semantic implementation also supports whole-document embeddings and sentence-chunked embeddings, so a query can match a movie through either an overall description or a particularly relevant part of that description.

Cosine similarity ranks semantic and multimodal matches:

<p align="center"><img src="./images/cos_simil.svg" alt="Cosine similarity used to rank embeddings"></p>

The repository also includes related tools for keyword-only search, query enhancement and reranking, RAG answers, summaries and citations, result evaluation, image description, and image or text-plus-image search. Multimodal search is currently experimental and should be treated as a feature under test.

## Features

- **Semantic search** with `all-MiniLM-L6-v2`
- **Chunked semantic search** with fixed word chunks or sentence-aware chunks
- **Keyword search** with a simple term index and BM25 scoring
- **Hybrid search** with weighted score fusion or RRF
- **LLM-assisted retrieval** with query spelling correction, rewriting, expansion, reranking, and result evaluation
- **RAG generation** for answers, summaries, citations, and direct questions
- **Multimodal search** with CLIP text/image embeddings (experimental)
- **Image prompt rewriting** through OpenRouter
- **Precision@k, recall@k, and F1 evaluation** against a golden dataset

## Requirements

- **Python:** 3.11 or newer (`.python-version` selects 3.11 and `pyproject.toml` declares `>=3.11`)
- **Package manager:** `uv` (recommended)
- **Operating system:** macOS, Linux, or Windows with a compatible Python environment
- **Services:** internet access is needed to download models and, for LLM features, to call Google Gemini or OpenRouter

The main packages are:

| Package | Purpose |
|---|---|
| `sentence-transformers` | MiniLM semantic embeddings and the CLIP multimodal model |
| `torch` / `torchvision` | Embedding model runtime |
| `numpy` | Vector storage and numerical operations |
| `nltk` | Text/token utilities used by search |
| `google-genai` | Gemini API client for enhancement, reranking, evaluation, and RAG |
| `openai` | OpenAI-compatible client for OpenRouter image description |
| `pillow` | Local image loading |
| `python-dotenv` | Loading API keys from `.env` |
| `pytest` | Test suite |

## Installation

1. Clone or update the repository and enter it:

```bash
git clone <repository-url>
cd hybrid-multimodal-rag
```

2. Install `uv` if it is not already installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

3. Create the environment and install the locked dependencies:

```bash
uv sync
```

You can also use the virtual environment directly:

```bash
source .venv/bin/activate
python3 --version
```

4. Place the movie dataset at `data/movies.json`. The expected JSON structure is a top-level `movies` array containing objects with at least `id`, `title`, and `description`. If needed, download the course dataset:

```bash
curl -L "https://storage.googleapis.com/qvault-webapp-dynamic-assets/course_assets/course-rag-movies.json" -o data/movies.json
```

5. Create a `.env` file in the project root:

```dotenv
GEMINI_API_KEY=your_google_gemini_api_key
OPEN_ROUTER_API_KEY=your_openrouter_api_key
```

- `GEMINI_API_KEY` enables query rewriting/expansion, reranking, relevance evaluation, and RAG generation through the Gemini API.
- `OPEN_ROUTER_API_KEY` enables `describe-image`, which sends an image and text query through an OpenRouter vision model.

Both are optional for pure keyword, semantic, hybrid, and local CLIP operations. They are required for the specific LLM/OpenRouter commands described below. `.env` is ignored by Git and API keys should never be committed.

On first use, sentence-transformer and CLIP models are downloaded by Hugging Face and cached locally. This requires internet access and sufficient disk space.

## Data and caches

- `data/movies.json`: source movie database
- `data/stopwords.txt`: stopwords for keyword preprocessing
- `data/golden_dataset.json`: evaluation queries and relevant documents
- `data/paddington.jpeg`: example image
- `cache/`: generated semantic and keyword search artifacts
- `cli/logs/`: RRF debugging and reranking logs

Search embeddings are created or verified on demand. You can rebuild semantic document embeddings with:

```bash
python3 cli/semantic_search_cli.py verify-embeddings
python3 cli/semantic_search_cli.py embed-chunks
```

Build the BM25 index before using BM25 or hybrid search if `cache/index.pkl` or the supporting cache files are missing:

```bash
python3 cli/keyword_search_cli.py build
```

Default values such as result limits, chunk sizes, BM25 parameters, RRF `k`, and the CLIP image weight are in `cli/lib/search_utils.py`.

## Semantic search

`semantic_search_cli.py` verifies the embedding model and caches, generates embeddings, chunks text, and searches with cosine similarity.

```bash
# Verify the model
python3 cli/semantic_search_cli.py verify

# Verify or build whole-document embedding cache
python3 cli/semantic_search_cli.py verify-embeddings

# Generate an embedding for text or a query
python3 cli/semantic_search_cli.py embed-text "astronomy and orbital mechanics"
python3 cli/semantic_search_cli.py embed-query "lost city in the jungle"

# Search all movie descriptions
python3 cli/semantic_search_cli.py search "lost city in the jungle" --limit 10

# Build chunk embeddings, then search the best matching chunk per movie
python3 cli/semantic_search_cli.py embed-chunks
python3 cli/semantic_search_cli.py search-chunked "lost city in the jungle" --limit 10

# Inspect fixed word chunks
python3 cli/semantic_search_cli.py chunk "First sentence. Second sentence. Third sentence." --chunk-size 200 --overlap 20

# Inspect sentence-aware chunks
python3 cli/semantic_search_cli.py semantic-chunk "First sentence. Second sentence. Third sentence." --max-chunk-size 4 --overlap 1
```

Use `--help` for every command level:

```bash
python3 cli/semantic_search_cli.py --help
python3 cli/semantic_search_cli.py search --help
```

## Keyword search

`keyword_search_cli.py` provides simple unranked term matching and scored BM25 search. It can also inspect TF, IDF, TF-IDF, BM25 TF, and BM25 IDF values.

```bash
# Build the title-and-description index
python3 cli/keyword_search_cli.py build

# Build an index using titles only
python3 cli/keyword_search_cli.py build --title-only

# Simple and BM25 search
python3 cli/keyword_search_cli.py search "space adventure"
python3 cli/keyword_search_cli.py bm25search "space adventure" 1.5 0.75

# Term statistics
python3 cli/keyword_search_cli.py tf 42 galaxy
python3 cli/keyword_search_cli.py idf galaxy
python3 cli/keyword_search_cli.py tfidf 42 galaxy
python3 cli/keyword_search_cli.py bm25idf galaxy
python3 cli/keyword_search_cli.py bm25tf 42 galaxy 1.5 0.75 10
```

## Hybrid search

`hybrid_search_cli.py` combines BM25 and semantic search. Weighted search uses `--alpha` from 0 to 1: 0 uses only semantic scores and 1 uses only keyword scores. RRF ranks documents by the combined order of the underlying result lists.

```bash
# Normalize a list of scores
python3 cli/hybrid_search_cli.py normalize 0.12 0.85 1.40

# Weighted hybrid search
python3 cli/hybrid_search_cli.py weighted-search "time travel paradox" --alpha 0.5 --limit 10

# RRF hybrid search
python3 cli/hybrid_search_cli.py rrf-search "time travel paradox" --k 60 --limit 10

# RRF with query rewriting and cross-encoder reranking
python3 cli/hybrid_search_cli.py rrf-search "time travel paradox" --enhance rewrite --rerank-method cross_encoder --limit 10

# Enable RRF debug logging or Gemini relevance evaluation
python3 cli/hybrid_search_cli.py rrf-search "time travel paradox" --debug --evaluate
```

The `--enhance` options are `spell`, `rewrite`, and `expand`. Reranking options are `individual`, `batch`, and `cross_encoder`. The rerank and evaluation features require `GEMINI_API_KEY`.

## RAG answers and summaries

`augmented_generation_cli.py` performs RRF retrieval and sends the retrieved movie context to Gemini.

```bash
# Answer based on retrieved documents
python3 cli/augmented_generation_cli.py rag "time dilation near black holes" --limit 10

# Summarize relevant documents
python3 cli/augmented_generation_cli.py summarize "time dilation near black holes" --enhance expand --rerank-method cross_encoder

# Generate a source-cited response
python3 cli/augmented_generation_cli.py citations "time dilation near black holes" --k 60 --evaluate

# Answer a direct question using retrieved context
python3 cli/augmented_generation_cli.py question "What causes time dilation near a black hole?"
```

These commands require `GEMINI_API_KEY`. The optional `--enhance`, `--rerank-method`, and `--evaluate` flags have the same meanings as in hybrid search.

## Evaluation

`evaluation_cli.py` runs RRF search over `data/golden_dataset.json` and reports Precision@k, Recall@k, and F1 for each test case.

```bash
# Evaluate the default top 5 results
python3 cli/evaluation_cli.py

# Evaluate a custom result count
python3 cli/evaluation_cli.py --limit 10
```

## Image description

`describe_image_cli.py` uses OpenRouter to rewrite or synthesize an image and text prompt for image-to-movie search. The `--image` value is a local file path relative to the project root.

```bash
# Rewrite a prompt with the visual contents of an image
python3 cli/describe_image_cli.py --image data/paddington.jpeg

# Combine an image with a text question
python3 cli/describe_image_cli.py --image data/paddington.jpeg --query "What objects are on the table?"

# Run with a text query only
python3 cli/describe_image_cli.py --query "sunset over mountains"
```

This command requires `OPEN_ROUTER_API_KEY`.

## Experimental multimodal search

`multimodal_search_cli.py` uses `clip-ViT-B-32` to compare text and images with movie descriptions. The implementation is still being tested.

```bash
# Inspect the embedding dimensions for one or more images
python3 cli/multimodal_search_cli.py verify-image-embedding data/paddington.jpeg

# Search with a single image
python3 cli/multimodal_search_cli.py image-search data/paddington.jpeg

# Search with a text prompt and one or more images
python3 cli/multimodal_search_cli.py multimodal-search "red running shoes" data/paddington.jpeg
```

The first run downloads the CLIP model. Image-only and prompt-plus-image searches are best-effort and may require tuning of `COEFF_IMAGES_MULTIMODAL` in `cli/lib/search_utils.py`.

## Adapting to another database

To use a differently structured JSON file:

1. Update `DATA_PATH` in `cli/lib/search_utils.py`.
2. Update `load_database()` if the JSON shape differs.
3. Ensure documents contain `id`, `title`, and `description`, or update the embedding and result formatting code accordingly.
4. Rebuild the semantic, chunk, and keyword caches.

## Tests

Run the test suite from the project root:

```bash
python3 -m pytest
```

Some tests call Gemini and therefore require `GEMINI_API_KEY` and network access.

## Project structure

```text
cli/                 CLI entry points
cli/lib/             Search, embedding, API, and utility implementations
cache/               Generated indexes and embedding caches
data/                Movie data, stopwords, and evaluation dataset
images/              README documentation assets
tests/               Pytest test suite
```

## References

This project was developed while following a boot.dev retrieval-augmented generation course:

- <https://www.boot.dev/lessons/7a92d1c1-d202-481a-ae5f-14fc9f97b640>
