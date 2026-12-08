import mimetypes
import base64
from lib.search_utils import IMAGE_PATH
from lib.open_router_utils import IMAGE_MODEL, OPENAI_CLIENT

system_prompt = """
    Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
    - Synthesize visual and textual information
    - Focus on movie-specific details (actors, scenes, style, etc.)
    - Return only the rewritten query, without any additional commentary
    """

def describe_image_command(image: str | None = None, query: str | None = None):
    if not query or not query.strip():
        query = "There is no user supplied query."
    if image:
        with open(IMAGE_PATH / image, mode = 'rb') as img:
            print("image read as binary")
            response, content = model_response(img, query)        
            print(f"Rewritten query: {content.strip()}")
            if response.usage is not None:
                print(f"Total tokens:    {response.usage.total_tokens}")

def model_response(img, query: str):
    client = OPENAI_CLIENT

    source_name = getattr(img, "name", "")
    mime, _ = mimetypes.guess_type(source_name) if isinstance (source_name, str) else (None, None)
    mime = mime or "image/jpeg"

    img_bytes = img.read()
    b64_str = base64.b64encode(img_bytes).decode("utf-8")
    data_url = f"data:{mime};base64,{b64_str}"
    
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": system_prompt.strip()},
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": query.strip()},
            ],
        }
    ]
    response = client.chat.completions.create(
        model=IMAGE_MODEL,
        messages=messages
    )
    content = response.choices[0].message.content or ""
    if content is None:
        raise RuntimeError("No text in API response")
    print(f"Rewritten query: {content.strip()}")
    if response.usage is not None:
        print(f"Total tokens:    {response.usage.total_tokens}")
    return response, content