from dotenv import load_dotenv
import os
from openai import OpenAI
import logging
import time

IMAGE_MODEL="openrouter/free"

load_dotenv()
api_key = os.environ.get("OPEN_ROUTER_API_KEY")

def model_connection(try_limit=3, wait_time=3):
    """Initialize OpenAI connection with try limit"""
    for attempt in range(1,try_limit+1):
        try:
            client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
            return client
        except Exception as e:
            logging.warning(f"Attempt {attempt} failed: {e}")
            if attempt < try_limit:
                time.sleep(wait_time)
            else:
                raise ConnectionError(f"OpenAI connection failed after {try_limit} attempts.") from e
    
    return client

OPENAI_CLIENT = model_connection()