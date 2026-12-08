import json
from pathlib import Path

DEFAULT_SEARCH_LIMIT:int = 10 # number of search results provided
DEFAULT_CHUNK_SIZE: int = 200 # basic chunking chunk size by word count
DEFAULT_OVERLAP: int = 20 # basic chunking overlap by word count
DEFAULT_MAX_CHUNK_SIZE = 4 # semantic chunking max chunk size by number of sentences
DEFAULT_SEMANTIC_OVERLAP = 1 # semantic chunking overlap by number of sentences
BM25_K1 = 1.5 # K1 factor for BM25 keyword search scoring
BM25_B = 0.75 # K1 factor for BM25 keyword search scoring
ALPHA = 0.5 # weight for BM25 score in weighted hybrid search
K_RRF = 60 # weight for reciprocal ranked fusion
COEFF_IMAGES_MULTIMODAL = 0.7 # Wieght coefficient (between 0 and 1) applied to images used in multimodal search ; the prompt has the rest of the weight

PROJECT_PATH = Path(__file__).resolve().parent.parent.parent
DATA_PATH = PROJECT_PATH / "data" / "movies.json"
STOPWORD_PATH = PROJECT_PATH / "data" / "stopwords.txt"
IMAGE_PATH = PROJECT_PATH #PROJECT_PATH / "data" (changed to work properly with boot.dev)
CACHE_PATH = PROJECT_PATH / "cache"
MOVIE_EMBEDDINGS_PATH = PROJECT_PATH / "cache" / "movie_embeddings.npy"
MOVIE_EMBEDDINGS_MAP_PATH = PROJECT_PATH / "cache" / "movie_embeddings_map.pkl"
CHUNK_EMBEDDINGS_PATH = PROJECT_PATH / "cache" / "chunk_embeddings.npy"
CHUNK_METADATA_PATH = PROJECT_PATH / "cache" / "chunk_metadata.json"
GOLDEN_DATASET_PATH = PROJECT_PATH / "data" / "golden_dataset.json"
LOGGING_PATH = PROJECT_PATH / "cli" / "logs"

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-TinyBERT-L2-v2"
CLIP_MODEL_NAME = "clip-ViT-B-32"

def load_database():
    with open(DATA_PATH) as f:
        return json.load(f)["movies"] 
    
def load_stopwords():
    with open(STOPWORD_PATH, "r") as f:
        stop = f.read().splitlines()
    return stop