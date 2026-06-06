"""
Phase 2: NLP-Personalised Feed Ranker

Combines user topic affinity profiles with the NLP topic model
and heuristic engagement signals to produce a personalised feed ranking.

Final score:
  personalised_score = 0.5 * affinity_score + 0.3 * heuristic_score + 0.2 * freshness_boost
"""

import numpy as np
import pandas as pd
from datetime import datetime
from nlp_topic_model import AgriTopicModel, generate_synthetic_posts_text, N_TOPICS, TOPIC_LABELS
from heuristic_ranker import score_post, generate_synthetic_posts, recency_score


def build_user_affinity_profile(
    interaction_history: list[dict],
    topic_model: AgriTopicModel,
    decay_factor: float = 0.8,
) -> np.ndarray:
    """
    Build a user's topic affinity vector from their interaction history.

    interaction_history: list of {post_text, interaction_type, timestamp}
    interaction_type weights: save > comment > like > view

    More recent interactions get higher weight (exponential decay by week).

    Returns: normalised affinity vector of shape (N_TOPICS,)
    """
    if not interaction_history:
        return np.ones(N_TOPICS) / N_TOPICS  # uniform prior

    INTERACTION_WEIGHTS = {"save": 4.0, "comment": 3.0, "like": 1.5, "share": 2.5, "view": 0.3}

    now = datetime.utcnow()
    texts = [h["post_text"] for h in interaction_history]
    topic_vectors = topic_model.topic_vector(texts)  # shape: (n_interactions, N_TOPICS)

    affinity = np.zeros(N_TOPICS)
    for i, interaction in enumerate(interaction_history):
        interaction_weight = INTERACTION_WEIGHTS.get(interaction.get("interaction_type", "view"), 0.3)

        # Temporal decay: interactions from weeks ago matter less
        age_weeks = (now - interaction["timestamp"]).total_seconds() / (3600 * 24 * 7)
        temporal_weight = decay_factor ** age_weeks

        affinity += interaction_weight * temporal_weight * topic_vectors[i]

    # Normalise to unit vector
    norm = np.linalg.norm(affinity)
    return affinity / (norm + 1e-8)


def personalised_rank(
    posts: list[dict],
    user: dict,
    topic_model: AgriTopicModel,
    user_affinity: np.ndarray,
    now: datetime | None = None,
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
) -> pd.DataFrame:
    """
    Rank feed posts combining three signals:
    - α: topic affinity match (NLP)
    - β: heuristic engagement score
    - γ: freshness boost for originals / platform highlights

    Parameters
    ----------
    alpha : weight for topic affinity (personalisation)
    beta  : weight for heuristic engagement score
    gamma : weight for freshness/original-content boost
    """
    if now is None:
        now = datetime.utcnow()

    post_texts = [p.get("text", p.get("topic", "general")) for p in posts]
    post_topic_vectors = topic_model.topic_vector(post_texts)  # (n_posts, N_TOPICS)

    results = []
    for i, post in enumerate(posts):
        # Topic affinity: dot product of user vector with post topic vector
        affinity_score = float(user_affinity @ post_topic_vectors[i])

        # Heuristic score (Phase 1)
        h_score = score_post(post, user, now)

        # Freshness boost: newer originals get a slight bump
        age_h = (now - post["created_at"]).total_seconds() / 3600
        freshness = float(np.exp(-age_h / 6))  # stronger decay than recency — 6h half-life

        final_score = alpha * affinity_score + beta * h_score + gamma * freshness

        results.append({
            **post,
            "affinity_score": round(affinity_score, 4),
            "heuristic_score": round(h_score, 4),
            "freshness": round(freshness, 4),
            "final_score": round(final_score, 4),
        })

    return (
        pd.DataFrame(results)
        .sort_values("final_score", ascending=False)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    from datetime import timedelta

    print("Training topic model...")
    corpus_df = generate_synthetic_posts_text(n=800, seed=42)
    topic_model = AgriTopicModel()
    topic_model.fit(corpus_df["text"].tolist())

    print("Building user affinity profile...")
    # Simulate a user who has mostly interacted with crop advice and mandi prices
    now = datetime.utcnow()
    interaction_history = [
        {"post_text": "wheat price mandi gehu bhav market sell",      "interaction_type": "save",    "timestamp": now - timedelta(days=2)},
        {"post_text": "crop disease pest spray treatment neem fasal",  "interaction_type": "comment", "timestamp": now - timedelta(days=5)},
        {"post_text": "msp minimum support price kisan government",    "interaction_type": "like",    "timestamp": now - timedelta(days=7)},
        {"post_text": "wheat sowing rabi beej seed gehu irrigation",   "interaction_type": "save",    "timestamp": now - timedelta(days=10)},
        {"post_text": "tractor machine equipment yantra pump drip",    "interaction_type": "view",    "timestamp": now - timedelta(days=14)},
    ]

    user_affinity = build_user_affinity_profile(interaction_history, topic_model)

    print(f"\nUser affinity profile (normalised):")
    for i, score in enumerate(user_affinity):
        topic_name = topic_model.cluster_to_topic.get(i, f"cluster_{i}")
        print(f"  {topic_name:30s}: {score:.3f}")

    print("\nGenerating personalised feed...")
    candidate_posts = generate_synthetic_posts(n=80, seed=99)
    # Add text to posts
    for post in candidate_posts:
        topic = post.get("topic", "community_social")
        from nlp_topic_model import AGRI_VOCABULARY
        words = list(AGRI_VOCABULARY.get(topic, ["general"]))
        post["text"] = " ".join(words[:8])

    user = {"user_id": "farmer_001", "state": "Punjab"}
    ranked = personalised_rank(candidate_posts, user, topic_model, user_affinity, now)

    display_cols = ["post_id", "topic", "state", "affinity_score", "heuristic_score", "final_score"]
    print("\nTop 10 personalised results:")
    print(ranked[display_cols].head(10).to_string(index=False))
