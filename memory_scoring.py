import math
from datetime import datetime
import numpy as np
from typing import List, Dict, Optional

# Configuration for embedding dimensions
EXPECTED_EMBEDDING_DIM = 768  # gte-multilingual-base dimension

def validate_embedding(embedding: list, context: str = "") -> bool:
    """
    Validate embedding dimensions and format.
    
    Args:
        embedding: List of floats representing the embedding
        context: Optional context string for error messages
        
    Returns:
        True if valid, False otherwise
    """
    if not embedding:
        print(f"[Embedding Validation {context}]: Empty embedding")
        return False
    
    if not isinstance(embedding, (list, np.ndarray)):
        print(f"[Embedding Validation {context}]: Invalid type {type(embedding)}")
        return False
    
    if len(embedding) != EXPECTED_EMBEDDING_DIM:
        print(f"[Embedding Validation {context}]: Wrong dimension {len(embedding)}, expected {EXPECTED_EMBEDDING_DIM}")
        return False
    
    return True

def calculate_saliency_score(text: str, entities: list) -> float:
    """
    Calculate saliency (importance) score based on content characteristics.
    
    Heuristics:
    - Has entities: 0.7-0.9
    - Contains question marks: +0.1
    - Contains important keywords: +0.1
    - Default: 0.5
    """
    score = 0.5
    
    # Boost for entities
    if entities and len(entities) > 0:
        entity_boost = min(0.3, len(entities) * 0.1)
        score += entity_boost
    
    # Boost for questions (user asking important things)
    if '?' in text:
        score += 0.1
    
    # Boost for important keywords
    important_keywords = ['important', 'remember', 'never forget', 'always', 'critical', 'urgent']
    text_lower = text.lower()
    if any(keyword in text_lower for keyword in important_keywords):
        score += 0.15
    
    # Clamp between 0 and 1
    return min(max(score, 0.0), 1.0)

def calculate_similarity_score(query_embedding: list, memory_embedding: list) -> float:
    """
    Calculate cosine similarity between query and memory embeddings.
    Returns a value between 0 and 1.
    
    Enhanced with dimension validation and better error handling.
    """
    if not query_embedding or not memory_embedding:
        print("[Similarity]: One or both embeddings are empty")
        return 0.0
    
    try:
        # Parse string embeddings if needed
        if isinstance(query_embedding, str):
            import json
            query_embedding = json.loads(query_embedding)
        if isinstance(memory_embedding, str):
            import json
            memory_embedding = json.loads(memory_embedding)
        
        # Validate dimensions
        if not validate_embedding(query_embedding, "query"):
            return 0.0
        if not validate_embedding(memory_embedding, "memory"):
            return 0.0
        
        # Convert to numpy arrays with explicit float64 type
        query_vec = np.array(query_embedding, dtype=np.float64)
        memory_vec = np.array(memory_embedding, dtype=np.float64)
        
        # Verify shapes match
        if query_vec.shape != memory_vec.shape:
            print(f"[Similarity Error]: Shape mismatch {query_vec.shape} vs {memory_vec.shape}")
            return 0.0
        
        # Check for NaN or infinite values
        if np.any(np.isnan(query_vec)) or np.any(np.isnan(memory_vec)):
            print("[Similarity Error]: NaN values detected in embeddings")
            return 0.0
        
        if np.any(np.isinf(query_vec)) or np.any(np.isinf(memory_vec)):
            print("[Similarity Error]: Infinite values detected in embeddings")
            return 0.0
        
        # Calculate norms
        norm_query = np.linalg.norm(query_vec)
        norm_memory = np.linalg.norm(memory_vec)
        
        # Check for zero vectors
        if norm_query == 0 or norm_memory == 0:
            print("[Similarity Error]: Zero vector detected")
            return 0.0
        
        # Cosine similarity
        dot_product = np.dot(query_vec, memory_vec)
        similarity = dot_product / (norm_query * norm_memory)
        
        # Clamp to valid range (handle floating point errors)
        similarity = np.clip(similarity, -1.0, 1.0)
        
        # Convert from [-1, 1] to [0, 1]
        normalized_similarity = float((similarity + 1) / 2)
        
        return normalized_similarity
        
    except json.JSONDecodeError as e:
        print(f"[Similarity Error]: JSON decode failed - {e}")
        return 0.0
    except ValueError as e:
        print(f"[Similarity Error]: Value error - {e}")
        return 0.0
    except Exception as e:
        print(f"[Similarity Error]: Unexpected error - {type(e).__name__}: {e}")
        return 0.0

def calculate_frequency_score(access_count: int) -> float:
    """
    Calculate frequency score based on access count.
    Uses logarithmic scaling to prevent over-weighting frequently accessed items.
    
    Args:
        access_count: Number of times the memory has been accessed
        
    Returns:
        Logarithmic frequency score
    """
    if access_count < 0:
        print(f"[Frequency Warning]: Negative access_count {access_count}, using 0")
        access_count = 0
    
    return math.log(access_count + 1)

def calculate_decay_score(last_accessed: datetime) -> float:
    """
    Calculate decay (recency) score based on time since last access.
    Uses logarithmic decay - recent memories have higher scores.
    
    Formula: 1 / log(days_since_last_access + e)
    
    Args:
        last_accessed: Datetime of last access
        
    Returns:
        Decay score between 0 and 1
    """
    try:
        if not isinstance(last_accessed, datetime):
            print(f"[Decay Warning]: Invalid datetime type {type(last_accessed)}")
            return 0.5
        
        # Make both datetimes timezone-aware for comparison
        from datetime import timezone
        now = datetime.now(timezone.utc)
        
        # Ensure last_accessed is timezone-aware
        if last_accessed.tzinfo is None:
            last_accessed = last_accessed.replace(tzinfo=timezone.utc)
        
        delta = now - last_accessed
        delta_days = max(delta.days, 1)  # Minimum 1 day to avoid division issues
        
        # For very recent access (same day), delta_days is 1
        # decay = 1 / log(1 + e) ≈ 0.77
        decay = 1.0 / math.log(delta_days + math.e)
        
        # Cap at 1.0
        return min(decay, 1.0)
        
    except (TypeError, AttributeError) as e:
        print(f"[Decay Error]: {type(e).__name__}: {e}")
        return 0.5
    except Exception as e:
        print(f"[Decay Error]: Unexpected error - {e}")
        return 0.5

def calculate_composite_score(
    decay_score: float,
    similarity_score: float,
    saliency_score: float,
    frequency_score: float,
    priority_label: Optional[str] = None
) -> float:
    """
    Calculate final composite score for memory prioritization.
    
    Uses configurable weights from config.py:
    - Recency (decay): configurable (default 40%)
    - Similarity: configurable (default 30%)
    - Saliency: configurable (default 20%)
    - Frequency: configurable (default 10%)
    
    Priority labels can override weights:
    - 'high': Boost by 0.3
    - 'medium': Boost by 0.1
    - 'low': No change
    
    Args:
        decay_score: Recency score (0-1)
        similarity_score: Semantic similarity (0-1)
        saliency_score: Inherent importance (0-1)
        frequency_score: Access frequency (logarithmic, ~0-3)
        priority_label: Optional priority override
        
    Returns:
        Composite score between 0 and 1
    """
    from config import settings
    
    # Validate inputs
    decay_score = max(0.0, min(1.0, decay_score))
    similarity_score = max(0.0, min(1.0, similarity_score))
    saliency_score = max(0.0, min(1.0, saliency_score))
    
    # Normalize frequency score to 0-1 range
    # Assuming max frequency_score around 5 (log(100+1) ≈ 4.6)
    normalized_freq = min(frequency_score / 5.0, 1.0)
    
    # Base composite score with configurable weights
    composite = (
        settings.WEIGHT_DECAY * decay_score +
        settings.WEIGHT_SIMILARITY * similarity_score +
        settings.WEIGHT_SALIENCY * saliency_score +
        settings.WEIGHT_FREQUENCY * normalized_freq
    )
    
    # Priority label boost
    if priority_label == 'high':
        composite = min(composite + 0.3, 1.0)
    elif priority_label == 'medium':
        composite = min(composite + 0.1, 1.0)
    # 'low' or None: no change
    
    return composite

def rank_memories(
    memories: List[Dict],
    query_embedding: list,
    threshold: float = 0.2,
    top_k: int = 10,
    update_db: bool = False
) -> List[Dict]:
    """
    Rank memories by composite score and return top K.
    
    Enhanced with better error handling and validation.
    
    Args:
        memories: List of memory dictionaries with scoring fields
        query_embedding: Embedding vector of current query
        threshold: Minimum composite score to include
        top_k: Maximum number of memories to return
        update_db: If True, save calculated scores back to database
    
    Returns:
        List of ranked memories with updated scores
    """
    # Validate query embedding
    if not validate_embedding(query_embedding, "query for ranking"):
        print("[Rank Memories Warning]: Invalid query embedding, using zero similarity")
        query_embedding = None
    
    scored_memories = []
    
    for i, memory in enumerate(memories):
        try:
            # Calculate similarity with current query
            if query_embedding is not None:
                similarity = calculate_similarity_score(
                    query_embedding,
                    memory.get('embedding', [])
                )
            else:
                similarity = 0.0
            
            memory['similarity_score'] = similarity
            
            # Calculate decay from last_accessed
            last_accessed = memory.get('last_accessed', datetime.utcnow())
            decay = calculate_decay_score(last_accessed)
            memory['decay_score'] = decay
            
            # Calculate frequency score
            access_count = memory.get('access_count', 0)
            freq = calculate_frequency_score(access_count)
            memory['frequency_score'] = freq
            
            # Calculate composite score
            composite = calculate_composite_score(
                decay_score=decay,
                similarity_score=similarity,
                saliency_score=memory.get('saliency_score', 0.5),
                frequency_score=freq,
                priority_label=memory.get('priority_label')
            )
            memory['composite_score'] = composite
            
            # Update database if requested
            if update_db and memory.get('id'):
                from supabase_client import update_memory_scores
                update_memory_scores(memory['id'], {
                    'similarity_score': similarity,
                    'decay_score': decay,
                    'frequency_score': freq,
                    'composite_score': composite
                })
            
            # Only include if above threshold
            if composite >= threshold:
                scored_memories.append(memory)
                
        except Exception as e:
            print(f"[Rank Memories Error]: Failed to score memory {i} - {e}")
            continue
    
    # Sort by composite score (descending)
    scored_memories.sort(key=lambda x: x.get('composite_score', 0), reverse=True)
    
    # Return top K
    return scored_memories[:top_k]

def format_memories_for_prompt(memories: List[Dict]) -> str:
    """
    Format ranked memories into a string suitable for LLM prompt injection.
    
    Args:
        memories: List of ranked memory dictionaries
        
    Returns:
        Formatted string for prompt injection
    """
    if not memories:
        return ""
    
    lines = ["Known facts (ranked by importance):"]
    
    for i, mem in enumerate(memories, 1):
        composite = mem.get('composite_score', 0)
        summary = mem.get('summary', mem.get('context_summary', ''))
        
        if not summary:
            continue
        
        # Determine label based on composite score
        if composite >= 0.7:
            label = "Recent, Important"
        elif composite >= 0.5:
            label = "Medium"
        else:
            label = "Low confidence"
        
        lines.append(f"- ({label}) {summary}")
    
    return "\n".join(lines)