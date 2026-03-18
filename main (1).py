"""
Movie Recommendation System — powered by Endee Vector Database
Backend: FastAPI + sentence-transformers + Endee
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from endee import Endee, Precision

# ── App setup ─────────────────────────────────────────────────────────
app = FastAPI(title="Movie Recommender", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ────────────────────────────────────────────────────────────
ENDEE_HOST = os.getenv("ENDEE_HOST", "http://localhost:8080")
INDEX_NAME  = "movies"
VECTOR_DIM  = 384  # all-MiniLM-L6-v2

# ── Movie dataset ─────────────────────────────────────────────────────
MOVIES = [
    {"id": "1",  "title": "Inception",             "genre": "Sci-Fi",    "rating": 8.8, "desc": "A thief enters dreams to steal secrets. Mind-bending heist inside layers of dreams. Surreal, thrilling, thought-provoking."},
    {"id": "2",  "title": "The Dark Knight",        "genre": "Action",    "rating": 9.0, "desc": "Batman battles the Joker, a criminal mastermind causing chaos in Gotham. Dark, intense superhero thriller."},
    {"id": "3",  "title": "Interstellar",           "genre": "Sci-Fi",    "rating": 8.6, "desc": "Astronauts travel through a wormhole near Saturn to find a new home for humanity. Emotional space epic."},
    {"id": "4",  "title": "The Shawshank Redemption","genre": "Drama",   "rating": 9.3, "desc": "A banker is wrongly imprisoned and builds a friendship with a fellow inmate. Story of hope and resilience."},
    {"id": "5",  "title": "Forrest Gump",           "genre": "Drama",     "rating": 8.8, "desc": "A kind-hearted man with low intelligence witnesses key US historical events. Heartwarming life journey."},
    {"id": "6",  "title": "The Matrix",             "genre": "Sci-Fi",    "rating": 8.7, "desc": "A hacker discovers reality is a simulation. Fights machines in a dystopian future. Action-packed and philosophical."},
    {"id": "7",  "title": "Avengers: Endgame",      "genre": "Action",    "rating": 8.4, "desc": "Superheroes unite to reverse Thanos destroying half the universe. Epic final battle, emotional farewell."},
    {"id": "8",  "title": "Parasite",               "genre": "Thriller",  "rating": 8.5, "desc": "A poor Korean family infiltrates a wealthy household. Dark, gripping social commentary on class inequality."},
    {"id": "9",  "title": "The Lion King",          "genre": "Animation", "rating": 8.5, "desc": "A lion cub flees after his father is murdered and returns to reclaim his kingdom. Emotional animated classic."},
    {"id": "10", "title": "Spirited Away",          "genre": "Animation", "rating": 8.6, "desc": "A girl gets trapped in a spirit world and works in a bathhouse to save her parents. Magical and imaginative."},
    {"id": "11", "title": "Pulp Fiction",           "genre": "Crime",     "rating": 8.9, "desc": "Interconnected crime stories in Los Angeles. Dark humor, violence, and unforgettable characters."},
    {"id": "12", "title": "The Godfather",          "genre": "Crime",     "rating": 9.2, "desc": "A powerful mafia family struggles for power in America. Legendary crime drama about loyalty and betrayal."},
    {"id": "13", "title": "Titanic",                "genre": "Romance",   "rating": 7.9, "desc": "A poor artist and a rich socialite fall in love aboard the doomed Titanic. Epic romance and tragedy."},
    {"id": "14", "title": "La La Land",             "genre": "Romance",   "rating": 8.0, "desc": "A jazz musician and aspiring actress fall in love in Los Angeles. Dreamlike musical about ambition and love."},
    {"id": "15", "title": "Get Out",                "genre": "Horror",    "rating": 7.7, "desc": "A Black man visits his white girlfriend's family and discovers something sinister. Social horror, deeply unsettling."},
    {"id": "16", "title": "A Quiet Place",          "genre": "Horror",    "rating": 7.5, "desc": "A family survives in silence to hide from monsters that hunt by sound. Tense, creative survival horror."},
    {"id": "17", "title": "Coco",                   "genre": "Animation", "rating": 8.4, "desc": "A boy accidentally enters the Land of the Dead and discovers his family's secret. Colorful and deeply emotional."},
    {"id": "18", "title": "Joker",                  "genre": "Thriller",  "rating": 8.4, "desc": "A failed comedian descends into madness and becomes the iconic villain Joker. Dark psychological character study."},
    {"id": "19", "title": "Dune",                   "genre": "Sci-Fi",    "rating": 8.0, "desc": "A noble heir travels to a desert planet with precious resources and discovers his destiny. Epic sci-fi world-building."},
    {"id": "20", "title": "Everything Everywhere", "genre": "Sci-Fi",    "rating": 7.8, "desc": "A laundromat owner discovers she can access parallel universes to save the multiverse. Chaotic, heartfelt, funny."},
]

# ── ML model & Endee client ───────────────────────────────────────────
print("Loading embedding model…")
model = SentenceTransformer("all-MiniLM-L6-v2")

client = Endee()
client.set_base_url(f"{ENDEE_HOST}/api/v1")

# ── Startup: create index and ingest movies ───────────────────────────
@app.on_event("startup")
def startup():
    existing = [idx["name"] for idx in client.list_indexes()]

    if INDEX_NAME not in existing:
        print(f"Creating Endee index '{INDEX_NAME}'…")
        client.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            space_type="cosine",
            precision=Precision.INT8,
        )

    index = client.get_index(INDEX_NAME)

    # Embed movie descriptions and upsert into Endee
    print("Ingesting movies into Endee…")
    texts   = [f"{m['title']}. {m['genre']} movie. {m['desc']}" for m in MOVIES]
    vectors = model.encode(texts, show_progress_bar=False).tolist()

    items = [
        {
            "id":     m["id"],
            "vector": vec,
            "meta":   m,
            "filter": {"genre": m["genre"]},
        }
        for m, vec in zip(MOVIES, vectors)
    ]
    index.upsert(items)
    print(f"✓ {len(MOVIES)} movies indexed in Endee.")

# ── Request/response schemas ──────────────────────────────────────────
class RecommendRequest(BaseModel):
    query: str          # e.g. "something thrilling with plot twists"
    genre: str = ""     # optional genre filter
    top_k: int  = 6

class MovieResult(BaseModel):
    id:         str
    title:      str
    genre:      str
    rating:     float
    desc:       str
    similarity: float

# ── Endpoints ─────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/recommend", response_model=list[MovieResult])
def recommend(req: RecommendRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    index      = client.get_index(INDEX_NAME)
    query_vec  = model.encode([req.query], show_progress_bar=False)[0].tolist()

    # Optional genre filter
    query_filter = [{"genre": {"$eq": req.genre}}] if req.genre else None

    results = index.query(
        vector=query_vec,
        top_k=req.top_k,
        filter=query_filter,
    )

    return [
        MovieResult(
            id=r.meta["id"],
            title=r.meta["title"],
            genre=r.meta["genre"],
            rating=r.meta["rating"],
            desc=r.meta["desc"],
            similarity=round(r.similarity, 3),
        )
        for r in results
    ]


@app.get("/genres")
def genres():
    return sorted({m["genre"] for m in MOVIES})


# ── Serve frontend ─────────────────────────────────────────────────────
if os.path.isdir("frontend"):
    app.mount("/static", StaticFiles(directory="frontend"), name="static")

    @app.get("/")
    def root():
        return FileResponse("frontend/index.html")
