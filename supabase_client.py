from supabase import create_client, Client
import os
from dotenv import load_dotenv
from datetime import datetime
from typing import List, Dict, Optional
import json
from datetime import datetime, timezone 

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# Configuration for embedding dimensions
EXPECTED_EMBEDDING_DIM = 768  # gte-multilingual-base dimension

def validate_embedding_data(embedding: any) -> Optional[List[float]]:
    """
    Validate and convert embedding to proper format.
    
    Args:
        embedding: Raw embedding data (list, string, or other)
        
    Returns:
        List of floats if valid, None otherwise
    """
    if not embedding:
        return None
    
    # If already a list
    if isinstance(embedding, list):
        if len(embedding) != EXPECTED_EMBEDDING_DIM:
            print(f"[Embedding Validation]: Wrong dimension {len(embedding)}, expected {EXPECTED_EMBEDDING_DIM}")
            return None
        return embedding
    
    # If string, try to parse
    if isinstance(embedding, str):
        try:
            parsed = json.loads(embedding)
            if isinstance(parsed, list) and len(parsed) == EXPECTED_EMBEDDING_DIM:
                return parsed
            else:
                print(f"[Embedding Validation]: Parsed dimension mismatch")
                return None
        except json.JSONDecodeError:
            print(f"[Embedding Validation]: JSON decode failed")
            return None
    
    # Try to convert to list
    try:
        converted = list(embedding)
        if len(converted) == EXPECTED_EMBEDDING_DIM:
            return converted
        else:
            print(f"[Embedding Validation]: Converted dimension mismatch")
            return None
    except:
        print(f"[Embedding Validation]: Cannot convert to list")
        return None

def save_chat_turn(
    user_id_owner: str,
    session_id: str,
    query: str,
    response: str,
    summary: str,
    entities: list,
    context_summary: Optional[str],
    turn_index: int,
    embedding: list,
    saliency_score: float
):
    """
    Save a chat turn with memory metadata.
    Enhanced with embedding validation.
    """
    # Validate embedding before saving
    validated_embedding = validate_embedding_data(embedding)
    if validated_embedding is None:
        print(f"[Save Warning]: Invalid embedding for turn {turn_index}, using empty vector")
        validated_embedding = [0.0] * EXPECTED_EMBEDDING_DIM
    
    data = {
        "user_id_owner": user_id_owner,
        "session_id": session_id,
        "query": query,
        "response": response,
        "summary": summary,
        "entities": entities,
        "context_summary": context_summary,
        "turn_index": turn_index,
        "embedding": validated_embedding,
        "saliency_score": saliency_score,
        "similarity_score": 0.0,
        "frequency_score": 0.0,
        "decay_score": 1.0,
        "composite_score": saliency_score,  # Initial composite = saliency
        "last_accessed": datetime.now(timezone.utc).isoformat(),
        "access_count": 0,
        "priority_label": None
    }
    
    try:
        result = supabase.table("chat_history").insert(data).execute()
        print(f"[Save Success]: Turn {turn_index} saved with embedding dim {len(validated_embedding)}")
        return result
    except Exception as e:
        print(f"[Save Error]: Failed to save turn {turn_index} - {e}")
        raise

def get_recent_chat_history(user_id_owner: str, session_id: str, limit: int = 5):
    """
    Get recent chat history (for context summary generation).
    """
    try:
        res = supabase.table("chat_history")\
            .select("id, query, response, summary, context_summary, entities")\
            .eq("user_id_owner", user_id_owner)\
            .eq("session_id", session_id)\
            .order("created_at", desc=True)\
            .limit(limit)\
            .execute()
        return res.data or []
    except Exception as e:
        print(f"[Get Recent History Error]: {e}")
        return []

def get_memories_for_ranking(
    user_id_owner: str,
    session_id: str,
    limit: int = 50
) -> List[Dict]:
    """
    Get candidate memories with all scoring fields for ranking.
    Retrieves more candidates than needed so we can score and filter them.
    Enhanced with better embedding handling and validation.
    """
    try:
        res = supabase.table("chat_history")\
            .select(
                "id, summary, context_summary, embedding, saliency_score, "
                "similarity_score, frequency_score, decay_score, composite_score, "
                "last_accessed, access_count, priority_label, turn_index"
            )\
            .eq("user_id_owner", user_id_owner)\
            .eq("session_id", session_id)\
            .order("composite_score", desc=True)\
            .limit(limit)\
            .execute()
        
        memories = res.data or []
        
        # Process and validate each memory
        valid_memories = []
        for mem in memories:
            try:
                # Convert last_accessed strings to datetime objects
                if isinstance(mem.get('last_accessed'), str):
                    try:
                        mem['last_accessed'] = datetime.fromisoformat(
                            mem['last_accessed'].replace('Z', '+00:00')
                        )
                    except:
                        mem['last_accessed'] = datetime.utcnow()
                elif not isinstance(mem.get('last_accessed'), datetime):
                    mem['last_accessed'] = datetime.utcnow()
                
                # Validate and convert embedding
                raw_embedding = mem.get('embedding')
                validated_embedding = validate_embedding_data(raw_embedding)
                
                if validated_embedding is None:
                    print(f"[Memory Warning]: Invalid embedding for memory {mem.get('id')}, skipping")
                    continue
                
                mem['embedding'] = validated_embedding
                
                # Ensure numeric fields have valid defaults
                mem['saliency_score'] = float(mem.get('saliency_score', 0.5))
                mem['similarity_score'] = float(mem.get('similarity_score', 0.0))
                mem['frequency_score'] = float(mem.get('frequency_score', 0.0))
                mem['decay_score'] = float(mem.get('decay_score', 1.0))
                mem['composite_score'] = float(mem.get('composite_score', 0.5))
                mem['access_count'] = int(mem.get('access_count', 0))
                
                valid_memories.append(mem)
                
            except Exception as e:
                print(f"[Memory Processing Error]: Failed to process memory {mem.get('id')} - {e}")
                continue
        
        print(f"[Get Memories]: Retrieved {len(valid_memories)}/{len(memories)} valid memories")
        return valid_memories
        
    except Exception as e:
        print(f"[Get Memories Error]: {e}")
        return []

def search_memories_by_embedding(
    user_id_owner: str,
    session_id: str,
    query_embedding: list,
    limit: int = 50
) -> List[Dict]:
    """
    Search memories using vector similarity.
    Uses pgvector's cosine similarity operator.
    
    Note: Supabase Python client doesn't directly support vector operators yet,
    so we fall back to getting candidates and scoring in Python.
    """
    try:
        # Validate query embedding
        validated_query = validate_embedding_data(query_embedding)
        if validated_query is None:
            print("[Vector Search Warning]: Invalid query embedding, falling back to standard retrieval")
            return get_memories_for_ranking(user_id_owner, session_id, limit)
        
        # For now, use standard retrieval and rank in Python
        # TODO: Implement RPC function for native vector similarity search
        return get_memories_for_ranking(user_id_owner, session_id, limit)
        
    except Exception as e:
        print(f"[Vector Search Error]: {e}")
        return get_memories_for_ranking(user_id_owner, session_id, limit)

def update_memory_access(memory_ids: List[str]):
    """
    Update last_accessed and access_count for memories that were injected.
    Legacy function - use update_memory_access_batch instead.
    """
    update_memory_access_batch(memory_ids)

def update_memory_access_batch(memory_ids: List[str]):
    """
    Batch update memory access metadata.
    More efficient than individual updates.
    Enhanced with better error handling.
    """
    if not memory_ids:
        return
    
    try:
        # Get current access counts
        res = supabase.table("chat_history")\
            .select("id, access_count")\
            .in_("id", memory_ids)\
            .execute()
        
        if not res.data:
            print("[Update Access Warning]: No memories found to update")
            return
        
        # Update each memory
        updated_count = 0
        for mem in res.data:
            try:
                supabase.table("chat_history").update({
                    "last_accessed": datetime.now(timezone.utc).isoformat(),
                    "access_count": mem["access_count"] + 1
                }).eq("id", mem["id"]).execute()
                updated_count += 1
            except Exception as e:
                print(f"[Update Access Error]: Failed to update memory {mem['id']} - {e}")
                continue
        
        print(f"[Update Access]: Updated {updated_count}/{len(memory_ids)} memories")
        
    except Exception as e:
        print(f"[Update Access Batch Error]: {e}")

def update_memory_scores(memory_id: str, scores: Dict):
    """
    Update computed scores for a memory.
    Enhanced with validation and error handling.
    """
    try:
        # Validate score values
        validated_scores = {}
        for key, value in scores.items():
            if key in ['similarity_score', 'decay_score', 'frequency_score', 'composite_score']:
                try:
                    validated_scores[key] = float(value)
                except (TypeError, ValueError):
                    print(f"[Update Scores Warning]: Invalid {key} value {value}, skipping")
                    continue
            else:
                validated_scores[key] = value
        
        if not validated_scores:
            print(f"[Update Scores Warning]: No valid scores to update for {memory_id}")
            return
        
        supabase.table("chat_history").update(validated_scores).eq("id", memory_id).execute()
        
    except Exception as e:
        print(f"[Update Scores Error]: Failed to update memory {memory_id} - {e}")

def update_entities_by_id(
    user_id_owner: str,
    session_id: str,
    latest_count: int,
    context_summary: str,
    merged_entities: list
):
    """
    Update context summary and entities for recent turns.
    Enhanced with error handling.
    """
    try:
        res = supabase.table("chat_history")\
            .select("id")\
            .eq("user_id_owner", user_id_owner)\
            .eq("session_id", session_id)\
            .order("created_at", desc=True)\
            .limit(latest_count)\
            .execute()

        records = res.data or []
        if len(records) < latest_count:
            print(f"[Update Entities Warning]: Found {len(records)} records, expected {latest_count}")
            if not records:
                return

        # Update most recent turn
        latest_id = records[0]['id']
        supabase.table("chat_history").update({
            "context_summary": context_summary,
            "entities": merged_entities
        }).eq("id", latest_id).execute()

        # Clear entities in older turns
        for r in records[1:]:
            supabase.table("chat_history").update({"entities": []}).eq("id", r['id']).execute()
        
        print(f"[Update Entities]: Updated context summary for turn {latest_id}")
        
    except Exception as e:
        print(f"[Update Entities Error]: {e}")

def get_turn_count(user_id_owner: str, session_id: str) -> int:
    """
    Get total number of turns in a session.
    """
    try:
        res = supabase.table("chat_history")\
            .select("id", count="exact")\
            .eq("user_id_owner", user_id_owner)\
            .eq("session_id", session_id)\
            .execute()
        return res.count or 0
    except Exception as e:
        print(f"[Get Turn Count Error]: {e}")
        return 0

def set_memory_priority(memory_id: str, priority_label: str):
    """
    Set priority label for a memory ('high', 'medium', 'low', or None).
    Enhanced with validation.
    """
    valid_priorities = ['high', 'medium', 'low', None]
    
    if priority_label not in valid_priorities:
        print(f"[Set Priority Warning]: Invalid priority '{priority_label}', must be one of {valid_priorities}")
        return
    
    try:
        supabase.table("chat_history").update({
            "priority_label": priority_label
        }).eq("id", memory_id).execute()
        
        print(f"[Set Priority]: Memory {memory_id} priority set to '{priority_label}'")
        
    except Exception as e:
        print(f"[Set Priority Error]: Failed to update memory {memory_id} - {e}")

def verify_embedding_dimensions(user_id_owner: str, session_id: str) -> Dict:
    """
    Utility function to verify embedding dimensions in the database.
    Useful for migration and debugging.
    
    Returns:
        Dictionary with verification results
    """
    try:
        res = supabase.table("chat_history")\
            .select("id, turn_index, embedding")\
            .eq("user_id_owner", user_id_owner)\
            .eq("session_id", session_id)\
            .execute()
        
        memories = res.data or []
        
        results = {
            "total": len(memories),
            "correct_dim": 0,
            "wrong_dim": 0,
            "invalid": 0,
            "issues": []
        }
        
        for mem in memories:
            embedding = validate_embedding_data(mem.get('embedding'))
            
            if embedding is None:
                results["invalid"] += 1
                results["issues"].append({
                    "id": mem["id"],
                    "turn_index": mem.get("turn_index"),
                    "issue": "Invalid or missing embedding"
                })
            elif len(embedding) == EXPECTED_EMBEDDING_DIM:
                results["correct_dim"] += 1
            else:
                results["wrong_dim"] += 1
                results["issues"].append({
                    "id": mem["id"],
                    "turn_index": mem.get("turn_index"),
                    "issue": f"Wrong dimension: {len(embedding)}, expected {EXPECTED_EMBEDDING_DIM}"
                })
        
        return results
        
    except Exception as e:
        print(f"[Verify Embeddings Error]: {e}")
        return {
            "total": 0,
            "correct_dim": 0,
            "wrong_dim": 0,
            "invalid": 0,
            "issues": [],
            "error": str(e)
        }