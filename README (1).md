# 🎬 CineMatch — AI Movie Recommendation System

> Semantic movie recommendations powered by **Endee Vector Database** and sentence embeddings.

---

## Overview

CineMatch lets users describe what they want to watch in plain English —
*"a mind-bending thriller with plot twists"* — and returns the most
semantically similar movies using vector search. Unlike keyword search,
this understands meaning, not just matching words.

---

## System Design

```
User types a query
        │
        ▼
Sentence-BERT embeds query → 384-dimensional vector
        │
        ▼
Endee performs ANN search (HNSW cosine similarity)
        │
        ▼
Top-K most similar movies returned with match scores
        │
        ▼
FastAPI sends results → Frontend displays cards
```

---

## How Endee is Used

| Step | What happens |
|---|---|
| **Startup** | 20 movie descriptions are embedded and upserted into an Endee cosine index |
| **Query time** | User query is embedded, then `index.query()` finds nearest vectors |
| **Filtering** | Optional genre filter uses Endee's `$eq` filter operator |
| **Similarity scores** | Each result includes a cosine similarity score (0–1) |

Endee handles all vector storage, HNSW indexing, and ANN search.
No other database is needed.

---

## Tech Stack

- **Backend:** Python, FastAPI
- **Vector DB:** [Endee](https://github.com/endee-io/endee)
- **Embeddings:** `sentence-transformers` (all-MiniLM-L6-v2, 384-dim)
- **Frontend:** Vanilla HTML/CSS/JS (served by FastAPI)

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- Docker (for running Endee locally)

### 1. Clone this repo
```bash
git clone https://github.com/YOUR_USERNAME/endeepro
cd endeepro
```

### 2. Start Endee with Docker
```bash
docker compose up -d
```
Endee is now running at `http://localhost:8080`

### 3. Create virtual environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the app
```bash
uvicorn main:app --reload
```

### 6. Open in browser
Visit `http://localhost:8000`

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/recommend` | Get movie recommendations |
| GET | `/genres` | List all available genres |

### Example request
```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"query": "something scary with psychological horror", "top_k": 5}'
```

---

## Endee Repository

- Official repo: https://github.com/endee-io/endee
- This project forks and extends Endee's capabilities for recommendation use cases.
