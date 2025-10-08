"""
Configuration Management for Chat History Memory System
========================================================
Centralizes all configuration settings with environment variable support.
"""

import os
from dotenv import load_dotenv
from typing import List

load_dotenv()

class Settings:
    """Application settings with environment variable overrides."""
    
    # ============================================================
    # Server Configuration
    # ============================================================
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "5000"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")  # DEBUG, INFO, WARNING, ERROR
    
    # ============================================================
    # CORS Configuration
    # ============================================================
    CORS_ORIGINS: List[str] = os.getenv(
        "CORS_ORIGINS", 
        "*"  # In production, specify exact origins: "https://yourapp.com,https://api.yourapp.com"
    ).split(",")
    
    # ============================================================
    # Memory System Configuration
    # ============================================================
    
    # Enable/disable memory retrieval by default
    MEMORY_ENABLED_BY_DEFAULT: bool = os.getenv(
        "MEMORY_ENABLED_BY_DEFAULT", 
        "true"
    ).lower() == "true"
    
    # Minimum composite score to include a memory
    # Range: 0.0 - 1.0
    # Lower = more memories, Higher = only most relevant
    MEMORY_RETRIEVAL_THRESHOLD: float = float(os.getenv(
        "MEMORY_RETRIEVAL_THRESHOLD", 
        "0.2"
    ))
    
    # Maximum number of memories to return/inject
    # Typical: 5-20
    MEMORY_TOP_K: int = int(os.getenv(
        "MEMORY_TOP_K", 
        "10"
    ))
    
    # Number of candidate memories to retrieve before ranking
    # Should be larger than TOP_K for better filtering
    # Typical: 50-200
    MEMORY_CANDIDATE_LIMIT: int = int(os.getenv(
        "MEMORY_CANDIDATE_LIMIT", 
        "50"
    ))
    
    # ============================================================
    # Context Summary Configuration
    # ============================================================
    
    # Generate context summary every N turns
    # Typical: 3-5 turns
    CONTEXT_SUMMARY_INTERVAL: int = int(os.getenv(
        "CONTEXT_SUMMARY_INTERVAL", 
        "3"
    ))
    
    # ============================================================
    # Embedding Configuration
    # ============================================================
    
    # Expected embedding dimensions (must match model)
    # gte-multilingual-base: 768
    # text-embedding-3-small: 1536
    EMBEDDING_DIMENSIONS: int = int(os.getenv(
        "EMBEDDING_DIMENSIONS", 
        "768"
    ))
    
    # ============================================================
    # Memory Scoring Weights
    # ============================================================
    
    # Weights for composite score calculation
    # Must sum to 1.0 for proper normalization
    WEIGHT_DECAY: float = float(os.getenv("WEIGHT_DECAY", "0.4"))      # Recency
    WEIGHT_SIMILARITY: float = float(os.getenv("WEIGHT_SIMILARITY", "0.3"))  # Relevance
    WEIGHT_SALIENCY: float = float(os.getenv("WEIGHT_SALIENCY", "0.2"))    # Importance
    WEIGHT_FREQUENCY: float = float(os.getenv("WEIGHT_FREQUENCY", "0.1"))   # Usage
    
    # Validate weights sum to 1.0
    @property
    def weights_valid(self) -> bool:
        total = self.WEIGHT_DECAY + self.WEIGHT_SIMILARITY + self.WEIGHT_SALIENCY + self.WEIGHT_FREQUENCY
        return abs(total - 1.0) < 0.01
    
    # ============================================================
    # Database Configuration
    # ============================================================
    
    # Supabase configuration (loaded from .env)
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "")
    
    # OpenAI configuration (for summarization)
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    
    # ============================================================
    # Feature Flags
    # ============================================================
    
    # Enable detailed logging for memory operations
    DEBUG_MEMORY: bool = os.getenv("DEBUG_MEMORY", "false").lower() == "true"
    
    # Enable performance metrics logging
    LOG_PERFORMANCE: bool = os.getenv("LOG_PERFORMANCE", "false").lower() == "true"
    
    # Validate embeddings on every save (slower but safer)
    VALIDATE_EMBEDDINGS: bool = os.getenv("VALIDATE_EMBEDDINGS", "true").lower() == "true"
    
    # ============================================================
    # Rate Limiting (for production)
    # ============================================================
    
    # Maximum requests per minute per user
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
    
    # ============================================================
    # Validation
    # ============================================================
    
    def validate(self) -> List[str]:
        """
        Validate configuration and return list of errors.
        """
        errors = []
        
        # Check required environment variables
        if not self.SUPABASE_URL:
            errors.append("SUPABASE_URL is required")
        if not self.SUPABASE_KEY:
            errors.append("SUPABASE_KEY is required")
        if not self.OPENAI_API_KEY:
            errors.append("OPENAI_API_KEY is required")
        
        # Validate weights
        if not self.weights_valid:
            errors.append(
                f"Memory scoring weights must sum to 1.0, got {self.WEIGHT_DECAY + self.WEIGHT_SIMILARITY + self.WEIGHT_SALIENCY + self.WEIGHT_FREQUENCY}"
            )
        
        # Validate thresholds
        if not 0.0 <= self.MEMORY_RETRIEVAL_THRESHOLD <= 1.0:
            errors.append(f"MEMORY_RETRIEVAL_THRESHOLD must be between 0.0 and 1.0, got {self.MEMORY_RETRIEVAL_THRESHOLD}")
        
        # Validate memory limits
        if self.MEMORY_TOP_K > self.MEMORY_CANDIDATE_LIMIT:
            errors.append(f"MEMORY_TOP_K ({self.MEMORY_TOP_K}) should be <= MEMORY_CANDIDATE_LIMIT ({self.MEMORY_CANDIDATE_LIMIT})")
        
        return errors
    
    def print_config(self):
        """Print current configuration (safe for logging)."""
        print("\n" + "="*60)
        print("Chat History Memory System - Configuration")
        print("="*60)
        print(f"Server: {self.HOST}:{self.PORT}")
        print(f"Log Level: {self.LOG_LEVEL}")
        print(f"\nMemory Settings:")
        print(f"  Enabled by Default: {self.MEMORY_ENABLED_BY_DEFAULT}")
        print(f"  Retrieval Threshold: {self.MEMORY_RETRIEVAL_THRESHOLD}")
        print(f"  Top K: {self.MEMORY_TOP_K}")
        print(f"  Candidate Limit: {self.MEMORY_CANDIDATE_LIMIT}")
        print(f"\nScoring Weights:")
        print(f"  Decay (Recency): {self.WEIGHT_DECAY}")
        print(f"  Similarity: {self.WEIGHT_SIMILARITY}")
        print(f"  Saliency: {self.WEIGHT_SALIENCY}")
        print(f"  Frequency: {self.WEIGHT_FREQUENCY}")
        print(f"\nContext Summary:")
        print(f"  Interval: Every {self.CONTEXT_SUMMARY_INTERVAL} turns")
        print(f"\nEmbedding:")
        print(f"  Dimensions: {self.EMBEDDING_DIMENSIONS}")
        print(f"\nFeature Flags:")
        print(f"  Debug Memory: {self.DEBUG_MEMORY}")
        print(f"  Log Performance: {self.LOG_PERFORMANCE}")
        print(f"  Validate Embeddings: {self.VALIDATE_EMBEDDINGS}")
        print("="*60 + "\n")

# Create global settings instance
settings = Settings()

# Validate on import
validation_errors = settings.validate()
if validation_errors:
    print("\n⚠️  Configuration Errors:")
    for error in validation_errors:
        print(f"  - {error}")
    print("\nPlease check your .env file and environment variables.\n")
    # In production, you might want to raise an exception here
    # raise ValueError("Invalid configuration")

# Print configuration on startup (only if not in test mode)
if os.getenv("ENV") != "test":
    settings.print_config()