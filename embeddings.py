# import os
# from openai import OpenAI
# from dotenv import load_dotenv

# load_dotenv()

# client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# EMBEDDING_MODEL = "text-embedding-3-small"

# def generate_embedding(text: str) -> list:
#     """
#     Generate embedding vector for the given text.
#     Returns a list of floats (1536 dimensions for text-embedding-3-small).
#     """
#     try:
#         response = client.embeddings.create(
#             model=EMBEDDING_MODEL,
#             input=text
#         )
#         return response.data[0].embedding
#     except Exception as e:
#         print(f"[Embedding Error: {e}]")
#         return [0.0] * 1536  # Return zero vector on error

# def generate_query_embedding(query: str) -> list:
#     """
#     Generate embedding for a user query.
#     Useful for semantic search against stored memories.
#     """
#     return generate_embedding(query)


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
