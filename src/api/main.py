
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from src.components.inference import RecommenderService
from src.utils.common import load_json
from src.api.schemas import (
    RecommendationResponse,
    RecommendationItem,
    BatchRecommendationRequest,
    BatchRecommendationResponse,
    HealthResponse,
    UserInfoResponse,
    StatsResponse,
)


service: RecommenderService = None
stats: dict = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service, stats
    print("Loading recommender service...")
    service = RecommenderService(params_path="params.yaml")
    service.load()

    stats_path = os.path.join(service.config["production_dir"], "stats.json")
    stats = load_json(stats_path)

    print("Service ready ✅")
    yield
    print("Shutting down...")


app = FastAPI(
    title="LightGCN Movie Recommender API",
    description="Serve movie recommendations from a trained LightGCN model",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
def root():
    return {
        "message": "LightGCN Recommender API",
        "docs": "/docs",
        "endpoints": [
            "/health",
            "/stats",
            "/recommend/{user_id}",
            "/recommend/batch",
            "/user/{user_id}",
        ],
    }


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    return HealthResponse(
        status="ok" if service and service.model else "not_ready",
        model_loaded=service is not None and service.model is not None,
        num_users=stats["num_users"] if stats else 0,
        num_items=stats["num_movies"] if stats else 0,
        device=str(service.device) if service else "unknown",
    )


@app.get("/stats", response_model=StatsResponse, tags=["System"])
def get_stats():
    if not stats:
        raise HTTPException(status_code=503, detail="Service not ready")
    return StatsResponse(
        num_users=stats["num_users"],
        num_items=stats["num_movies"],
        num_train_interactions=stats["num_train_interactions"],
        num_test_interactions=stats["num_test_interactions"],
    )


@app.get("/recommend/{user_id}", response_model=RecommendationResponse, tags=["Recommendations"])
def recommend(
    user_id: int,
    top_k: int = Query(10, ge=1, le=100),
    exclude_seen: bool = Query(True),
):
    if service is None or service.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    result = service.recommend(user_id=user_id, top_k=top_k, exclude_seen=exclude_seen)

    if "error" in result and result["error"]:
        return RecommendationResponse(
            user_id=user_id,
            top_k=top_k,
            recommendations=[],
            error=result["error"],
        )

    items = [RecommendationItem(**r) for r in result["recommendations"]]
    return RecommendationResponse(
        user_id=result["user_id"],
        top_k=result["top_k"],
        recommendations=items,
    )


@app.post("/recommend/batch", response_model=BatchRecommendationResponse, tags=["Recommendations"])
def recommend_batch(request: BatchRecommendationRequest):
    if service is None or service.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = []
    for uid in request.user_ids:
        result = service.recommend(
            user_id=uid, top_k=request.top_k, exclude_seen=request.exclude_seen
        )
        if "error" in result and result["error"]:
            results.append(RecommendationResponse(
                user_id=uid, top_k=request.top_k, recommendations=[], error=result["error"]
            ))
        else:
            items = [RecommendationItem(**r) for r in result["recommendations"]]
            results.append(RecommendationResponse(
                user_id=result["user_id"], top_k=result["top_k"], recommendations=items
            ))

    return BatchRecommendationResponse(results=results)


@app.get("/user/{user_id}", response_model=UserInfoResponse, tags=["Users"])
def user_info(user_id: int, limit: int = Query(20, ge=1, le=200)):
    if service is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    if user_id not in service.artifacts["user_to_idx"]:
        return UserInfoResponse(
            user_id=user_id, exists=False, num_seen_items=0, seen_movies=[]
        )

    user_idx = service.artifacts["user_to_idx"][user_id]
    seen = list(service.artifacts["train_user_items"].get(user_idx, set()))

    movies = []
    for movie_idx in seen[:limit]:
        mid = service.artifacts["idx_to_movie"][int(movie_idx)]
        title = service.artifacts["movie_id_to_title"].get(mid, "Unknown")
        movies.append({"movie_id": int(mid), "title": title})

    return UserInfoResponse(
        user_id=user_id,
        exists=True,
        num_seen_items=len(seen),
        seen_movies=movies,
    )
