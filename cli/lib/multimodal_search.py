import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoModel
from lib.search_utils import load_database, CLIP_MODEL_NAME, COEFF_IMAGES_MULTIMODAL

# Get a model
#model = AutoModel.from_pretrained("jinaai/jina-clip-v2", trust_remote_code=True) # trust allows extra code to be downloaded from HuggingFace


# Model to generate multimodal embeddings (a single text string and a single image)
class MultimodalSearch:
    def __init__(self, prompt: str | None = None, image_paths: list[str] | None = []):
        # Checks on inputs
        for path in image_paths:
            if not isinstance(path, str):
                raise TypeError("Image path must be supplied as a string.")
        # Variables
        self.model_name = CLIP_MODEL_NAME
        self.model = SentenceTransformer(self.model_name)
        self.prompt = prompt
        self.image_paths = image_paths
        self.docs = load_database()
        self.texts = self._extract_texts() # Reference documents restructured for embeddings generation
        
        # Embeddings
        self.prompt_embeddings = self._generate_text_embeddings(self.prompt)
        self.image_embeddings = self._generate_image_embeddings(self.image_paths)
        self.combined_embedding = self._generate_combined_embeddings()
        self.text_embeddings = self._generate_text_embeddings(self.texts)
        
    
    #import database and store each film + description as an item in a list   
    def _extract_texts(self):
        texts = []
        for doc in self.docs:
            texts.append(f"{doc['title']}: {doc['description']}")
        return texts

    # Generate embeddings for each element of a list of strings
    def _generate_text_embeddings(self, texts: list[str] | None = None):
        if not texts:
            return []
        return self.model.encode(texts, convert_to_tensor=True)

    # Generate embeddings for each image (supplied via image path) in a list
    def _generate_image_embeddings(self, image_paths: list[str] | None = None):
        if not image_paths:
            return []
        image_embeddings = []
        for path in image_paths:
            image = Image.open(path, "r")
            image_embeddings.extend(self.model.encode([image], convert_to_tensor=True))
        return image_embeddings
    
    def _generate_combined_embeddings(self):
        if COEFF_IMAGES_MULTIMODAL > 1 or COEFF_IMAGES_MULTIMODAL < 0:
            raise ValueError("Weights used for the combined embeddings in multimodal search are outside of bounds [0,1]. Check value of COEFF_IMAGES_MULTIMODAL.")
        # No images -> use prompt embeddings only
        nb_imgs = len(self.image_embeddings) 
        if nb_imgs < 1:
            return self.prompt_embeddings
        # Images included with prompt -> use combined
        combined_embedding = ((1 - COEFF_IMAGES_MULTIMODAL) * self.prompt_embeddings) + (COEFF_IMAGES_MULTIMODAL / nb_imgs * sum(self.image_embeddings)) # adjusted for number of images
        return combined_embedding

    def _score_and_sort(self, embedding, limit=5):
        scored_docs = []
        for text_embedding, doc in zip(self.text_embeddings, self.docs):
            score = self.similarity_cosine(text_embedding, embedding)
            scored_doc = {id: doc['id'], 'score': score, 'title': doc['title'], 'description': doc['description']}
            scored_docs.append(scored_doc)
        scored_docs_sorted = sorted(scored_docs, key=lambda x: x['score'], reverse=True)
        return scored_docs_sorted[0:limit]

    def search_with_image(self, image_path, limit=5):
        image_embedding = self._generate_image_embeddings([image_path])[0] #Take first element of list (there should only be one)
        scored_docs_sorted = self._score_and_sort(image_embedding)
        return scored_docs_sorted

    def search_with_prompt_and_images(self, limit=5):
            combined_embedding = self._generate_combined_embeddings()
            scored_docs_sorted = self._score_and_sort(combined_embedding)
            return scored_docs_sorted

    # Compare similarity of a single string and a single image via embeddings
    def similarity_cosine(self, text_embedding, image_embedding):
        text_embedding = text_embedding.unsqueeze(0) # Correct dimensions to 1 (the text tensor is squeezed to dim 0)
        similarity = torch.cosine_similarity(text_embedding, image_embedding)
        return round(similarity.item(), 3)

# Verify the embeddings shape of a single image
def verify_image_embedding_command(image_paths):
    MMS_image = MultimodalSearch(None, image_paths) #prompt est None
    for img_embedding in MMS_image.image_embeddings:
        print(f"Embedding shape: {img_embedding.shape[1]} dimensions")

#Search with single image
def image_search_command(image_path):
    MMS_search = MultimodalSearch()
    scored_results = MMS_search.search_with_image(image_path)
    print_top_scores(scored_results)

def multimodal_search_command(prompt, image_paths):
     MMS_search = MultimodalSearch(prompt, image_paths)
     scored_results = MMS_search.search_with_prompt_and_images()
     print_top_scores(scored_results)

def print_top_scores(scored_results):
    # Print top scoring docs
    for i, item in enumerate(scored_results):
        # Format the score to 3 decimals
        score = '{0:.3f}'.format(item['score'])
        # Limit description length
        desc = item['description']
        if len(desc) > 100:
            desc = f"{desc[0:100]}..."
        print(f"{i+1}. {item['title']} (similarity: {score})\n   {desc}")
        # Add spacing between results
        if i < len(scored_results):
            print("")