from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from summarizer import generate_summary
from ner import extract_entities
from embeddings import generate_embedding, generate_query_embedding
from memory_scoring import (
    calculate_saliency_score,
    rank_memories,
    format_memories_for_prompt
)
from supabase_client import (
    save_chat_turn,
    get_recent_chat_history,
    update_entities_by_id,
    get_turn_count,
    get_memories_for_ranking,
    update_memory_access_batch
)
from config import settings
import json
import uvicorn
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Chat History Memory System",
    description="Advanced chat system with semantic memory retrieval and scoring",
    version="1.0.0"
)

# CORS middleware for web applications
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatTurn(BaseModel):
    user_id_owner: str
    session_id: str
    user_query: str
    llm_response: str
    use_memory: Optional[bool] = None  # None = use default from config

    class Config:
        schema_extra = {
            "example": {
                "user_id_owner": "user_123",
                "session_id": "session_abc",
                "user_query": "What programming languages do I know?",
                "llm_response": "Based on our previous conversations, you are proficient in Python and have been using it for 5 years.",
                "use_memory": True
            }
        }

@app.post("/chat")
async def handle_chat(turn: ChatTurn):
    """
    Unified chat endpoint with intelligent memory retrieval.
    
    Memory is enabled by default and can be controlled via:
    - Request parameter: use_memory (true/false)
    - Environment variable: MEMORY_ENABLED_BY_DEFAULT
    
    When memory is enabled:
    - Retrieves relevant past conversations
    - Ranks by composite score (similarity + saliency + frequency + decay)
    - Injects context for LLM
    - Updates access metadata
    
    Returns:
        - Turn summary and metadata
        - Context summary (every 3 turns)
        - Memory context (if memory enabled)
        - Extracted entities
    """
    try:
        # Determine if memory should be used
        should_use_memory = turn.use_memory if turn.use_memory is not None else settings.MEMORY_ENABLED_BY_DEFAULT
        
        logger.info(f"Processing chat turn for user={turn.user_id_owner}, session={turn.session_id}, memory={should_use_memory}")
        
        # ============================================================
        # PHASE 1: Memory Retrieval (if enabled)
        # ============================================================
        memory_context = None
        memories_used = 0
        ranked_memories = []
        
        if should_use_memory:
            logger.info("Retrieving and ranking memories...")
            
            try:
                # Generate query embedding for similarity search
                query_embedding = generate_query_embedding(turn.user_query)
                
                # Get candidate memories
                candidate_memories = get_memories_for_ranking(
                    user_id_owner=turn.user_id_owner,
                    session_id=turn.session_id,
                    limit=settings.MEMORY_CANDIDATE_LIMIT
                )
                
                # Rank memories by composite score
                ranked_memories = rank_memories(
                    memories=candidate_memories,
                    query_embedding=query_embedding,
                    threshold=settings.MEMORY_RETRIEVAL_THRESHOLD,
                    top_k=settings.MEMORY_TOP_K,
                    update_db=True  # Save calculated scores to database
                )
                
                # Format memories for prompt injection
                memory_context = format_memories_for_prompt(ranked_memories)
                memories_used = len(ranked_memories)
                
                # Update access metadata for selected memories
                memory_ids = [mem['id'] for mem in ranked_memories]
                if memory_ids:
                    update_memory_access_batch(memory_ids)
                    logger.info(f"Updated access metadata for {len(memory_ids)} memories")
                
                logger.info(f"Retrieved {memories_used} relevant memories")
                
            except Exception as e:
                logger.error(f"Error in memory retrieval: {e}", exc_info=True)
                # Continue without memory if retrieval fails
                memory_context = None
                memories_used = 0
        
        # ============================================================
        # PHASE 2: Process Current Turn
        # ============================================================
        
        # Extract entities from query and response
        query_entities = extract_entities(turn.user_query)
        response_entities = extract_entities(turn.llm_response)
        all_entities = query_entities + response_entities
        
        logger.info(f"Extracted {len(all_entities)} entities")
        
        # Generate turn-level summary
        turn_summary_input = (
            f"User: {turn.user_query}\nAssistant: {turn.llm_response}\n\nSummarize this chat turn:"
        )
        turn_summary = generate_summary(turn_summary_input)
        
        # Generate embedding for the summary
        summary_embedding = generate_embedding(turn_summary)
        
        # Calculate saliency score
        combined_text = f"{turn.user_query} {turn.llm_response}"
        saliency = calculate_saliency_score(combined_text, all_entities)
        
        logger.info(f"Calculated saliency score: {saliency:.3f}")
        
        # Get current turn count
        turn_count = get_turn_count(turn.user_id_owner, turn.session_id) + 1
        
        # ============================================================
        # PHASE 3: Save to Database
        # ============================================================
        
        save_chat_turn(
            user_id_owner=turn.user_id_owner,
            session_id=turn.session_id,
            query=turn.user_query,
            response=turn.llm_response,
            summary=turn_summary,
            entities=all_entities,
            context_summary=None,  # Set later if it's a multiple of 3
            turn_index=turn_count,
            embedding=summary_embedding,
            saliency_score=saliency
        )
        
        logger.info(f"Saved turn {turn_count} to database")
        
        # ============================================================
        # PHASE 4: Generate Context Summary (every 3 turns)
        # ============================================================
        
        context_summary = None
        if turn_count % settings.CONTEXT_SUMMARY_INTERVAL == 0:
            logger.info(f"Generating context summary for turn {turn_count}")
            
            try:
                # Get recent turns
                recent_turns = get_recent_chat_history(
                    turn.user_id_owner, 
                    turn.session_id, 
                    limit=settings.CONTEXT_SUMMARY_INTERVAL
                )
                
                # Build chat context
                recent_chat = "\n".join([
                    f"User: {t['query']}\nAssistant: {t['response']}" 
                    for t in reversed(recent_turns)
                ])
                
                # Merge entities from these turns
                combined_entities = []
                for t in recent_turns:
                    ents = t.get("entities", [])
                    if isinstance(ents, str):
                        try:
                            ents = json.loads(ents)
                        except Exception:
                            ents = []
                    combined_entities.extend(ents)
                
                # Generate context summary
                context_summary_input = (
                    f"{recent_chat}\n\nSummarize the above conversation with one paragraphs format only:"
                )
                context_summary = generate_summary(context_summary_input)
                
                # Update the database with context summary and merged entities
                update_entities_by_id(
                    user_id_owner=turn.user_id_owner,
                    session_id=turn.session_id,
                    latest_count=settings.CONTEXT_SUMMARY_INTERVAL,
                    context_summary=context_summary,
                    merged_entities=combined_entities
                )
                
                logger.info(f"Context summary generated and saved")
                
            except Exception as e:
                logger.error(f"Error generating context summary: {e}", exc_info=True)
                context_summary = None
        
        # ============================================================
        # PHASE 5: Build Response
        # ============================================================
        
        response_data = {
            "status": "ok",
            "summary": turn_summary,
            "context_summary": context_summary,
            "entities": all_entities,
            "turn_index": turn_count,
            "saliency_score": saliency,
            "memory_enabled": should_use_memory
        }
        
        # Add memory info only if memory was used
        if should_use_memory:
            response_data["memory_context"] = memory_context
            response_data["memories_used"] = memories_used
        
        logger.info(f"Successfully processed turn {turn_count}")
        
        return response_data
        
    except Exception as e:
        logger.error(f"Error processing chat turn: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/memories/retrieve")
async def retrieve_memories(
    user_id_owner: str,
    session_id: str,
    query: str,
    top_k: int = None,
    threshold: float = None
):
    """
    Standalone endpoint to retrieve relevant memories for a query.
    Useful for testing or for pre-fetching context.
    
    Parameters:
        - user_id_owner: User identifier
        - session_id: Session identifier
        - query: Search query
        - top_k: Maximum memories to return (default from config)
        - threshold: Minimum composite score (default from config)
    
    Returns:
        - Ranked memories with scores
        - Formatted context string
        - Total count
    """
    try:
        # Use config defaults if not specified
        top_k = top_k if top_k is not None else settings.MEMORY_TOP_K
        threshold = threshold if threshold is not None else settings.MEMORY_RETRIEVAL_THRESHOLD
        
        logger.info(f"Retrieving memories for query: '{query[:50]}...'")
        
        # Generate query embedding
        query_embedding = generate_query_embedding(query)
        
        # Get candidate memories
        candidate_memories = get_memories_for_ranking(
            user_id_owner=user_id_owner,
            session_id=session_id,
            limit=settings.MEMORY_CANDIDATE_LIMIT
        )
        
        # Rank memories
        ranked_memories = rank_memories(
            memories=candidate_memories,
            query_embedding=query_embedding,
            threshold=threshold,
            top_k=top_k,
            update_db=True  # Save calculated scores
        )
        
        # Format for prompt
        memory_context = format_memories_for_prompt(ranked_memories)
        
        logger.info(f"Retrieved {len(ranked_memories)} memories")
        
        return {
            "status": "ok",
            "query": query,
            "memories": ranked_memories,
            "formatted_context": memory_context,
            "total_found": len(ranked_memories),
            "threshold_used": threshold,
            "top_k_used": top_k
        }
        
    except Exception as e:
        logger.error(f"Error retrieving memories: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error retrieving memories: {str(e)}")

@app.get("/session/stats")
async def get_session_stats(
    user_id_owner: str,
    session_id: str
):
    """
    Get statistics for a chat session.
    
    Returns:
        - Total turns
        - Average saliency score
        - Average composite score
        - Most accessed memory count
        - Session age
    """
    try:
        from supabase_client import supabase
        
        # Get memory stats using database function
        result = supabase.rpc('get_memory_stats', {
            'p_user_id': user_id_owner,
            'p_session_id': session_id
        }).execute()
        
        if result.data:
            stats = result.data[0] if isinstance(result.data, list) else result.data
            return {
                "status": "ok",
                "user_id": user_id_owner,
                "session_id": session_id,
                "statistics": stats
            }
        else:
            return {
                "status": "ok",
                "user_id": user_id_owner,
                "session_id": session_id,
                "statistics": {
                    "total_turns": 0,
                    "avg_saliency": 0,
                    "avg_composite": 0,
                    "most_accessed_count": 0,
                    "oldest_access": None
                }
            }
            
    except Exception as e:
        logger.error(f"Error getting session stats: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error getting stats: {str(e)}")

@app.get("/health")
async def health_check():
    """
    Health check endpoint for monitoring and load balancers.
    """
    return {
        "status": "healthy",
        "version": "1.0.0",
        "memory_enabled": settings.MEMORY_ENABLED_BY_DEFAULT,
        "config": {
            "memory_threshold": settings.MEMORY_RETRIEVAL_THRESHOLD,
            "memory_top_k": settings.MEMORY_TOP_K,
            "context_interval": settings.CONTEXT_SUMMARY_INTERVAL
        }
    }

@app.get("/")
async def root():
    """
    Root endpoint with API information.
    """
    return {
        "message": "Chat History Memory System API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "chat": "POST /chat - Main chat endpoint with memory",
            "retrieve": "GET /memories/retrieve - Search memories",
            "stats": "GET /session/stats - Session statistics"
        }
    }

if __name__ == "__main__":
    uvicorn.run(
        app, 
        host=settings.HOST, 
        port=settings.PORT,
        log_level=settings.LOG_LEVEL.lower()
    )