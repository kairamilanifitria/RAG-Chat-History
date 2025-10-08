# 🧠 Chat History Memory System

> Intelligent Chat Memory Retrieval, Ranking, and Summarization

---

## 🚀 Overview

The **Chat History Memory System** is an intelligent memory module for conversational AI — built to store, recall, and prioritize past chat history in a way that mimics human memory.

Instead of recalling every message, it uses **semantic embeddings**, **saliency scoring**, and **multi-factor composite ranking** to retrieve only the most relevant and useful information for each new query.

### ✨ Key Features

* Contextual memory injection for LLMs
* Entity extraction for long-term knowledge building
* Automatic conversation summarization every few turns
* Composite scoring (relevance + recency + saliency + frequency)
* Supabase integration for persistence

---

## 🧩 System Architecture

| File                   | Description                                                                                          |
| ---------------------- | ---------------------------------------------------------------------------------------------------- |
| **main.py**            | FastAPI service exposing endpoints for chat handling, memory retrieval, and session statistics.      |
| **embeddings.py**      | Generates semantic embeddings for text using `gte-multilingual-base` (768D).                         |
| **memory_scoring.py**  | Core logic for ranking memories via composite scoring (recency + similarity + saliency + frequency). |
| **ner.py**             | Named Entity Recognition using `flair/ner-english-ontonotes-large`.                                  |
| **summarizer.py**      | Summarizes chat turns and context with `OpenAI GPT-4o-mini`.                                         |
| **supabase_client.py** | Handles database operations: saving turns, fetching memories, updating access counts.                |
| **config.py**          | Central configuration and environment validation with defaults.                                      |

---

## 💡 Project Concept

Human memory is **selective** and **context-dependent** — not perfect recall. This system simulates that:

* Each chat turn is stored with summary, entities, embeddings, and saliency score.
* Relevant memories are retrieved using semantic similarity and weighted scoring.
* Old or unused memories decay over time.
* Context summaries are auto-generated every few turns.

---

## 🧮 Core Scoring Components

### 1. **Saliency Score**

Defined in `memory_scoring.py → calculate_saliency_score()`

Formula considers question marks, importance keywords, and entity count:

```text
base: 0.5
+0.1 → contains '?'
+0.15 → contains keywords ['important', 'remember', 'always', 'critical']
+0.1 × number_of_entities (max +0.3)
→ Clamped between 0.0 and 1.0
```

### 2. **Similarity Score**

Cosine similarity between query and memory embeddings:

```python
similarity = (cosine_similarity + 1) / 2
```

Embeddings generated using multilingual SentenceTransformer (768D).

### 3. **Decay Score (Recency)**

Based on time since last access:

```text
decay = 1 / log(days_since_last_access + e)
```

Recent memories ≈ 1.0; older ones decay over time.

### 4. **Frequency Score**

Rewards frequently recalled memories:

```text
frequency_score = log(access_count + 1)
```

Normalized by dividing by 5 in the final formula.

### 5. **Composite Score**

```text
composite =
  W_decay * decay +
  W_similarity * similarity +
  W_saliency * saliency +
  W_frequency * normalized_frequency
```

Default weights (configurable in `.env`):

| Weight              | Default | Meaning              |
| ------------------- | ------- | -------------------- |
| `WEIGHT_DECAY`      | 0.4     | Recency importance   |
| `WEIGHT_SIMILARITY` | 0.3     | Query relevance      |
| `WEIGHT_SALIENCY`   | 0.2     | Content importance   |
| `WEIGHT_FREQUENCY`  | 0.1     | Reinforcement effect |

Priority labels (`high`, `medium`, `low`) boost the score by +0.3 / +0.1.

---

## 🔄 Processing Flow

### Main Flow (`POST /chat`)

1. Receive user input and LLM response.
2. If `use_memory = true`:

   * Generate embedding for query.
   * Retrieve candidate memories from Supabase.
   * Rank them using the composite score.
   * Inject top results into the context.
   * Update `last_accessed` and `access_count`.
   * Extract entities and generate summaries.
   * Compute saliency and embeddings.
   * Save all data to Supabase.
3. Every *N* turns (default: 3), auto-summarize recent context.

**Response Example:**

```json
{
  "status": "ok",
  "summary": "User asked about past projects; assistant recalls Python chatbot.",
  "context_summary": "Summary of last few turns...",
  "entities": [{"text": "Python", "type": "LANGUAGE"}],
  "saliency_score": 0.75,
  "memory_context": "Known facts (ranked by importance):\n- (Recent, Important)...",
  "memories_used": 5
}
```

---

## 🗄️ Database Schema (Supabase)

**Table: `chat_history`**

| Field              | Type        | Description           |
| ------------------ | ----------- | --------------------- |
| `id`               | uuid        | Primary key           |
| `user_id_owner`    | text        | User identifier       |
| `session_id`       | text        | Chat session ID       |
| `query`            | text        | User input            |
| `response`         | text        | Assistant reply       |
| `summary`          | text        | Per-turn summary      |
| `context_summary`  | text        | Multi-turn summary    |
| `entities`         | jsonb       | Extracted entities    |
| `embedding`        | vector(768) | Semantic embedding    |
| `saliency_score`   | float       | Importance score      |
| `similarity_score` | float       | Query similarity      |
| `decay_score`      | float       | Recency score         |
| `frequency_score`  | float       | Access frequency      |
| `composite_score`  | float       | Final ranking value   |
| `last_accessed`    | timestamp   | Last retrieval time   |
| `access_count`     | int         | Times recalled        |
| `priority_label`   | text        | Optional priority tag |
| `created_at`       | timestamp   | Auto-generated        |

---

## ⚙️ Configuration

All settings are managed in `.env` (validated via `config.py`).

**Example:**

```bash
HOST=0.0.0.0
PORT=8000
OPENAI_API_KEY=your-openai-key
SUPABASE_URL=https://xyz.supabase.co
SUPABASE_KEY=your-supabase-key

MEMORY_ENABLED_BY_DEFAULT=true
MEMORY_RETRIEVAL_THRESHOLD=0.2
MEMORY_TOP_K=10
MEMORY_CANDIDATE_LIMIT=50

WEIGHT_DECAY=0.4
WEIGHT_SIMILARITY=0.3
WEIGHT_SALIENCY=0.2
WEIGHT_FREQUENCY=0.1
```

---

## 🧠 Strategy & Design Rationale

| Design Choice                        | Reason                                        |
| ------------------------------------ | --------------------------------------------- |
| **Supabase (PostgreSQL + pgvector)** | Efficient vector storage + semantic search    |
| **SentenceTransformer embeddings**   | Multilingual and fast embedding generation    |
| **Weighted scoring system**          | Mimics cognitive prioritization               |
| **Entity tracking (Flair NER)**      | Helps identify recurring subjects             |
| **Summarization every 3 turns**      | Keeps context compact and coherent            |
| **Decay function**                   | Prevents outdated information from dominating |
| **OpenAI GPT-4o-mini**               | Lightweight summarization model               |

---

## 🩺 Health Check

**Endpoint:** `GET /health`

Verifies configuration and returns memory system status.

---

### 👩‍💻 Author

Created with ❤️ by the ML team
