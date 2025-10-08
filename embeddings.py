from sentence_transformers import SentenceTransformer
import os

# Load model once at module level
model = SentenceTransformer('Alibaba-NLP/gte-multilingual-base', trust_remote_code=True)

def generate_embedding(text: str) -> list:
    """
    Generate embedding vector for the given text.
    Returns a list of floats (768 dimensions for gte-multilingual-base).
    """
    try:
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    except Exception as e:
        print(f"[Embedding Error: {e}]")
        return [0.0] * 768  # Return zero vector on error (768 dims for this model)

def generate_query_embedding(query: str) -> list:
    """
    Generate embedding for a user query.
    Useful for semantic search against stored memories.
    """
    return generate_embedding(query)
