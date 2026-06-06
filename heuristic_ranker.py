"""
Phase 1: Heuristic Feed Ranker

A fast, interpretable ranking function based on engagement signals.
Built before the NLP ranker — shipped in two weeks, gave immediate lift.

Score = w1 * recency + w2 * type_weight + w3 * regional_match + w4 * engagement_velocity

All weights are interpretable and can be tuned by the product team without
retraining any model.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


POST_TYPE_WEIGHTS = {
    "video":        1.0,
    "image_gallery":0.85,
    "image":        0.75,
    "poll":         0.70,
    "text":         0.55,
    "link":         0.50,
}

RANKER_WEIGHTS = {
    "recency":            0.30,
    "post_type":          0.20,
    "regional_match":     0.25,
    "engagement_velocity":0.25,
}


def recency_score(post_timestamp: datetime, now: datetime, decay_hours: float = 48.0) -> float:
    """
    Exponential decay: posts lose score as they age.
    Half-life = decay_hours / 2 ≈ 24h by default.
    """
    age_hours = (now - post_timestamp).total_seconds() / 3600
    return np.exp(-age_hours / decay_hours)


def engagement_velocity_score(
    likes_2h: int,
    comments_2h: int,
    shares_2h: int,
    post_age_hours: float,
    smoothing: int = 10,
) -> float:
    """
    Normalised engagement rate in the first 2 hours.
    Weighted: share > comment > like (descending value of intent signal).
    Smoothing prevents viral bias from tiny-audience posts.
    """
    weighted_engagements = 1.0 * likes_2h + 2.5 * comments_2h + 4.0 * shares_2h
    # Cap velocity window at 2h — after that, it's no longer "velocity"
    effective_window = min(post_age_hours, 2.0) if post_age_hours > 0 else 2.0
    velocity = weighted_engagements / (effective_window + smoothing)
    # Normalise to [0, 1] using a soft cap (posts rarely exceed 500 weighted engagements/hour)
    return min(1.0, velocity / 50.0)


def regional_match_score(post_state: str, user_state: str) -> float:
    """
    Binary for now — exact state match = 1, no match = 0.
    Can be extended to district-level or agro-climatic zone matching.
    """
    return 1.0 if post_state == user_state else 0.0


def score_post(post: dict, user: dict, now: datetime) -> float:
    """Score a single post for a given user."""
    post_time = post["created_at"]
    age_hours = (now - post_time).total_seconds() / 3600

    r = recency_score(post_time, now)
    t = POST_TYPE_WEIGHTS.get(post["post_type"], 0.5)
    reg = regional_match_score(post.get("state", ""), user.get("state", ""))
    vel = engagement_velocity_score(
        post.get("likes_2h", 0),
        post.get("comments_2h", 0),
        post.get("shares_2h", 0),
        age_hours,
    )

    w = RANKER_WEIGHTS
    score = w["recency"] * r + w["post_type"] * t + w["regional_match"] * reg + w["engagement_velocity"] * vel
    return round(score, 4)


def rank_feed(posts: list[dict], user: dict, now: datetime | None = None) -> pd.DataFrame:
    """Rank a list of candidate posts for a user."""
    if now is None:
        now = datetime.utcnow()

    scored = []
    for post in posts:
        s = score_post(post, user, now)
        scored.append({**post, "heuristic_score": s})

    return (
        pd.DataFrame(scored)
        .sort_values("heuristic_score", ascending=False)
        .reset_index(drop=True)
    )


def generate_synthetic_posts(n: int = 100, seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    now = datetime.utcnow()
    states = ["Maharashtra", "Punjab", "Uttar Pradesh", "Madhya Pradesh", "Rajasthan",
              "Karnataka", "Andhra Pradesh", "Gujarat", "Haryana", "Bihar"]
    post_types = list(POST_TYPE_WEIGHTS.keys())
    type_probs = [0.25, 0.20, 0.20, 0.10, 0.20, 0.05]

    posts = []
    for i in range(n):
        age_hours = rng.exponential(scale=12)
        created_at = now - timedelta(hours=float(age_hours))
        posts.append({
            "post_id": f"post_{i:04d}",
            "created_at": created_at,
            "post_type": rng.choice(post_types, p=type_probs),
            "state": rng.choice(states),
            "likes_2h": int(rng.integers(0, 200)),
            "comments_2h": int(rng.integers(0, 50)),
            "shares_2h": int(rng.integers(0, 20)),
            "topic": rng.choice(["crop_advice", "mandi_price", "weather", "livestock", "govt_scheme", "agri_tip"]),
        })
    return posts


if __name__ == "__main__":
    now = datetime.utcnow()
    posts = generate_synthetic_posts(50)
    user = {"user_id": "farmer_001", "state": "Punjab"}

    ranked = rank_feed(posts, user, now)

    print(f"Feed ranked for user in {user['state']}\n")
    display_cols = ["post_id", "post_type", "state", "topic", "likes_2h", "comments_2h", "heuristic_score"]
    print(ranked[display_cols].head(10).to_string(index=False))

    print(f"\nScore breakdown for top post:")
    top = ranked.iloc[0]
    age_h = (now - top["created_at"]).total_seconds() / 3600
    print(f"  Recency score:    {recency_score(top['created_at'], now):.3f}")
    print(f"  Post type weight: {POST_TYPE_WEIGHTS.get(top['post_type'], 0.5):.2f}")
    print(f"  Regional match:   {regional_match_score(top['state'], user['state']):.1f}")
    print(f"  Engagement vel:   {engagement_velocity_score(top['likes_2h'], top['comments_2h'], top['shares_2h'], age_h):.3f}")
    print(f"  Final score:      {top['heuristic_score']:.4f}")
