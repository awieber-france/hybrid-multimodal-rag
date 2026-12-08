import os
import logging
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_LLM = 'gemini-2.5-flash'
#GEMINI_LLM = 'gemini-2.5-flash-lite'
RERANK_WAIT_INTERVAL = 3 # Wait time in seconds between LLM requests during reranking of top results


def llm_connection(try_limit=3, wait_time=3):
    """Initializes the Gemini client with a retry mechanism."""
    for attempt in range(1, try_limit + 1):
        try:
            # If the client init itself is what fails:
            client = genai.Client(api_key=GEMINI_API_KEY)
            return client  # Success! Exit and return the client
            
        except Exception as e:
            logging.warning(f"Attempt {attempt} failed: {e}")
            if attempt < try_limit:
                time.sleep(wait_time)  # Brief pause before retrying
            else:
                raise ConnectionError(f"Gemini connection failed after {try_limit} attempts.") from e
            
GEMINI_CLIENT = llm_connection()