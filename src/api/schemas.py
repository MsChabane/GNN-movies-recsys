
from typing import List, Optional
from pydantic import BaseModel, Field


class RecommendationItem(BaseModel):
    rank: int
    movie_id: int
    title: str
    score: float


class RecommendationResponse(BaseModel):
    user_id: int
    top_k: int
    recommendations: List[RecommendationItem]
    error: Optional[str] = None


class BatchRecommendationRequest(BaseModel):
    user_ids: List[int] = Field(..., min_items=1, max_items=100)
    top_k: int = Field(10, ge=1, le=100)
    exclude_seen: bool = True


class BatchRecommendationResponse(BaseModel):
    results: List[RecommendationResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_users: int
    num_items: int
    device: str


class UserInfoResponse(BaseModel):
    user_id: int
    exists: bool
    num_seen_items: int
    seen_movies: List[dict]


class StatsResponse(BaseModel):
    num_users: int
    num_items: int
    num_train_interactions: int
    num_test_interactions: int
