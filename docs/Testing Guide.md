# 🧪 Complete Testing Guide (Swagger UI)

This guide provides a clean step-by-step procedure to test the Chat Memory System API using **Swagger UI**.

---

## ⚙️ Step 1: Start the Server

```bash
python main.py
```

## 🌐 Step 2: Open Swagger UI

```
http://127.0.0.1:5000/docs
```

---

## 🧩 Test Sequence

### ✅ Test 1: Health Check

**Endpoint:** `GET /health`

**Action:** Click **Try it out → Execute**

**Expected Response:**

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "memory_enabled": true,
  "config": {
    "memory_threshold": 0.2,
    "memory_top_k": 10,
    "context_interval": 3
  }
}
```

---

### 🧠 Test 2: First Chat Turn (Memory Disabled)

**Endpoint:** `POST /chat`

**Request Body:**

```json
{
  "user_id_owner": "test_alice",
  "session_id": "swagger_test_001",
  "user_query": "Hi! My name is Alice. I'm a software engineer at Google.",
  "llm_response": "Nice to meet you, Alice! Great to have a Google engineer here.",
  "use_memory": false
}
```

**Expected Response:**

```json
{
  "status": "ok",
  "summary": "Alice introduces herself...",
  "context_summary": null,
  "entities": [...],
  "turn_index": 1,
  "saliency_score": 0.7-0.9,
  "memory_enabled": false
}
```

**Check:** No `memory_context` field (since memory was disabled).

---

### 🧠 Test 3: Second Chat Turn (Memory Enabled)

**Endpoint:** `POST /chat`

**Request Body:**

```json
{
  "user_id_owner": "test_alice",
  "session_id": "swagger_test_001",
  "user_query": "I love Python programming! I've been using it for 5 years.",
  "llm_response": "Python is excellent! Have you worked with frameworks like PyTorch?"
}
```

**Expected Response:**

```json
{
  "status": "ok",
  "summary": "...",
  "context_summary": null,
  "entities": [...],
  "turn_index": 2,
  "saliency_score": 0.8+,
  "memory_enabled": true,
  "memory_context": "Known facts (ranked by importance):\n- ...",
  "memories_used": 1
}
```

**Check:**

* `memory_enabled: true`
* `memory_context` present
* `memories_used: 1` (retrieved Turn 1)

---

### 🧠 Test 4: Third Chat Turn (Context Summary Generated)

**Endpoint:** `POST /chat`

**Request Body:**

```json
{
  "user_id_owner": "test_alice",
  "session_id": "swagger_test_001",
  "user_query": "IMPORTANT: I prefer PyTorch over TensorFlow.",
  "llm_response": "That's a popular choice! PyTorch has great community support."
}
```

**Expected Response:**

```json
{
  "status": "ok",
  "summary": "...",
  "context_summary": "Alice, a software engineer at Google...",
  "entities": [...],
  "turn_index": 3,
  "saliency_score": 0.9+,
  "memory_enabled": true,
  "memory_context": "Known facts...",
  "memories_used": 2
}
```

**Check:**

* `turn_index: 3`
* `context_summary` is now populated
* `saliency_score` very high (has "IMPORTANT")
* `memories_used: 2`

---

### 🧠 Test 5: Retrieve Memories

**Endpoint:** `GET /memories/retrieve`

**Parameters:**

```
user_id_owner = test_alice
session_id = swagger_test_001
query = What do you know about my programming experience?
top_k = 5
threshold = 0.0
```

**Expected Response:**

```json
{
  "status": "ok",
  "query": "What do you know about my programming experience?",
  "memories": [
    {
      "id": "...",
      "summary": "...",
      "similarity_score": 0.7-0.9,
      "saliency_score": 0.8+,
      "frequency_score": 0.693,
      "access_count": 1,
      "composite_score": 0.7+,
      "turn_index": 2
    }
  ],
  "formatted_context": "Known facts (ranked by importance):\n- ...",
  "total_found": 3,
  "threshold_used": 0.0,
  "top_k_used": 5
}
```

**Check:**

* Python/PyTorch turns have high similarity
* `frequency_score > 0`
* `access_count > 0`

---

### 🧠 Test 6–7: Build More Chat History

**Test 6:** Fourth Turn

```json
{
  "user_id_owner": "test_alice",
  "session_id": "swagger_test_001",
  "user_query": "What's my favorite programming language?",
  "llm_response": "You love Python! You've been using it for 5 years."
}
```

**Test 7:** Fifth Turn

```json
{
  "user_id_owner": "test_alice",
  "session_id": "swagger_test_001",
  "user_query": "Which ML framework do I prefer?",
  "llm_response": "You prefer PyTorch over TensorFlow."
}
```

---

### 🧠 Test 8: Retrieve Again (Frequency Growth)

**Endpoint:** `GET /memories/retrieve`

**Expected Response:**

```json
{
  "memories": [
    {
      "similarity_score": 0.8,
      "frequency_score": 1.609,
      "access_count": 4,
      "composite_score": 0.75+
    }
  ]
}
```

**Check:**

* `frequency_score` increases (0.693 → 1.099 → 1.609)
* `access_count` increments (1 → 4)
* `composite_score` increases

---

### 📊 Test 9: Session Statistics

**Endpoint:** `GET /session/stats`

**Parameters:**

```
user_id_owner = test_alice
session_id = swagger_test_001
```

**Expected Response:**

```json
{
  "status": "ok",
  "user_id": "test_alice",
  "session_id": "swagger_test_001",
  "statistics": {
    "total_turns": 5,
    "avg_saliency": 0.8,
    "avg_composite": 0.7,
    "most_accessed_count": 4,
    "oldest_access": "2025-10-08T..."
  }
}
```

---

## ✅ Final Verification Checklist

* [ ] Server starts without configuration errors
* [ ] `/health` shows `memory_enabled: true`
* [ ] Turn 1 has **no** memory_context
* [ ] Turn 2+ has memory_context
* [ ] Turn 3 generates context_summary
* [ ] High saliency for messages with "IMPORTANT"
* [ ] Frequency and access count increase correctly
* [ ] `/memories/retrieve` ranks memories properly
* [ ] `/session/stats` shows accurate metrics
* [ ] No `[Decay Error]` messages in server logs

---

## 🧾 Database Verification (Supabase)

**Query:**

```sql
SELECT
  turn_index,
  LEFT(summary, 40) AS summary,
  ROUND(saliency_score::numeric, 2) AS saliency,
  ROUND(similarity_score::numeric, 2) AS similarity,
  ROUND(frequency_score::numeric, 2) AS frequency,
  access_count,
  ROUND(composite_score::numeric, 2) AS composite
FROM chat_history
WHERE session_id = 'swagger_test_001'
ORDER BY turn_index;
```

**Expected Pattern:**

* Turns with `IMPORTANT`: high saliency (≥ 0.9)
* Frequently accessed: high frequency (≥ 1.6)
* Recently accessed: high composite (≥ 0.7)

---

✅ **All tests passed** → Memory system behaves correctly under realistic chat scenarios.
