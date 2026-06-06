"""
NLP Topic Model for Agricultural Content

TF-IDF vectorisation on Hindi + regional language post text,
followed by K-Means clustering into agricultural topic clusters.

Topic clusters used for personalisation:
0: Crop advice & agronomy
1: Mandi prices & market information
2: Weather & seasonal farming
3: Livestock & dairy
4: Government schemes & subsidies
5: Equipment & mechanisation
6: Pest & disease management
7: General community / social
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from typing import Optional


TOPIC_LABELS = {
    0: "crop_advice",
    1: "mandi_price",
    2: "weather_seasonal",
    3: "livestock_dairy",
    4: "govt_schemes",
    5: "equipment_mechanisation",
    6: "pest_disease",
    7: "community_social",
}

N_TOPICS = len(TOPIC_LABELS)

# Synthetic agricultural vocabulary — in production, this is built from real post corpus
AGRI_VOCABULARY = {
    "crop_advice":    ["wheat", "rice", "gehu", "dhan", "maize", "makka", "sowing", "harvest", "kharif", "rabi", "seed", "beej", "crop", "fasal", "irrigation", "sinchai"],
    "mandi_price":    ["msp", "price", "bhav", "mandi", "market", "bazar", "rate", "sell", "bech", "profit", "faida", "quintal"],
    "weather":        ["rain", "barish", "temperature", "tapman", "monsoon", "drought", "sukha", "flood", "baarh", "forecast", "weather", "mausam"],
    "livestock":      ["cow", "gaay", "buffalo", "bhains", "milk", "doodh", "goat", "bakri", "poultry", "murga", "breed", "veterinary", "pashu"],
    "govt_schemes":   ["scheme", "yojana", "subsidy", "anudaan", "pm", "government", "sarkar", "loan", "rin", "kisan", "farmer", "registration"],
    "equipment":      ["tractor", "pump", "machine", "yantra", "spray", "sprinkler", "drip", "harvest machine", "thresher"],
    "pest_disease":   ["pest", "keeда", "disease", "bimari", "fungus", "aphid", "spray", "pesticide", "dawai", "treatment", "neem"],
    "community":      ["hello", "namaste", "share", "like", "photo", "village", "gaon", "farmer", "kisan", "experience", "anubhav"],
}


def generate_synthetic_posts_text(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic post text mimicking agricultural social content."""
    rng = np.random.default_rng(seed)

    topics = list(AGRI_VOCABULARY.keys())
    topic_probs = [0.20, 0.18, 0.12, 0.12, 0.12, 0.08, 0.10, 0.08]

    rows = []
    for i in range(n):
        topic = rng.choice(topics, p=topic_probs)
        vocab = AGRI_VOCABULARY[topic]

        # Simulate a post: 5-15 words drawn from topic vocabulary with noise
        n_words = rng.integers(5, 16)
        words = rng.choice(vocab, n_words, replace=True).tolist()
        # Add some cross-topic noise
        noise_topic = rng.choice(topics)
        noise_words = rng.choice(AGRI_VOCABULARY[noise_topic], 2, replace=True).tolist()
        words += noise_words

        rng.shuffle(words)
        text = " ".join(words)

        rows.append({
            "post_id": f"post_{i:05d}",
            "text": text,
            "true_topic": topic,
        })

    return pd.DataFrame(rows)


class AgriTopicModel:
    """
    TF-IDF + K-Means topic model for agricultural content.

    Steps:
    1. Fit TF-IDF vectoriser on post text corpus
    2. Cluster documents into N_TOPICS clusters with K-Means
    3. Assign human-readable topic labels to clusters
    4. For new posts: transform → cluster assignment
    """

    def __init__(self, n_topics: int = N_TOPICS):
        self.n_topics = n_topics
        self.vectoriser = TfidfVectorizer(
            max_features=2000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )
        self.kmeans = KMeans(n_clusters=n_topics, random_state=42, n_init=10)
        self.cluster_to_topic: dict[int, str] = {}
        self.is_fitted = False

    def fit(self, texts: list[str]):
        """Fit the TF-IDF vectoriser and K-Means cluster model."""
        X = self.vectoriser.fit_transform(texts)
        X_norm = normalize(X)  # L2 normalise before cosine-based clustering
        self.kmeans.fit(X_norm)

        # Auto-label clusters by top TF-IDF terms per cluster
        self.cluster_to_topic = self._label_clusters()
        self.is_fitted = True
        return self

    def _label_clusters(self) -> dict[int, str]:
        """
        Assign topic labels to clusters by matching top cluster terms
        to the vocabulary dictionaries. Greedy assignment.
        """
        feature_names = self.vectoriser.get_feature_names_out()
        labels = {}

        for cluster_id in range(self.n_topics):
            center = self.kmeans.cluster_centers_[cluster_id]
            top_indices = center.argsort()[::-1][:10]
            top_terms = set(feature_names[top_indices])

            best_match = "community_social"
            best_overlap = 0

            for topic_name, vocab in AGRI_VOCABULARY.items():
                overlap = len(top_terms & set(vocab))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_match = topic_name

            labels[cluster_id] = best_match

        return labels

    def predict(self, texts: list[str]) -> list[str]:
        """Assign topic labels to new posts."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() first")
        X = self.vectoriser.transform(texts)
        X_norm = normalize(X)
        cluster_ids = self.kmeans.predict(X_norm)
        return [self.cluster_to_topic.get(c, "community_social") for c in cluster_ids]

    def topic_vector(self, texts: list[str]) -> np.ndarray:
        """
        Returns a soft topic distribution per document (cluster distances).
        Used for building user affinity vectors in the personaliser.
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit() first")
        X = self.vectoriser.transform(texts)
        X_norm = normalize(X)
        distances = self.kmeans.transform(X_norm)  # distance to each centroid

        # Convert distances to soft assignments (inverse distance normalised)
        inv_dist = 1 / (distances + 1e-8)
        soft_assignments = inv_dist / inv_dist.sum(axis=1, keepdims=True)
        return soft_assignments


if __name__ == "__main__":
    print("Training agricultural topic model...\n")

    df = generate_synthetic_posts_text(n=1000)
    model = AgriTopicModel(n_topics=N_TOPICS)
    model.fit(df["text"].tolist())

    df["predicted_topic"] = model.predict(df["text"].tolist())

    print("Cluster label assignments:")
    for cluster_id, topic in model.cluster_to_topic.items():
        print(f"  Cluster {cluster_id}: {topic}")

    print("\nSample predictions:")
    sample = df.sample(10, random_state=42)[["post_id", "text", "true_topic", "predicted_topic"]]
    for _, row in sample.iterrows():
        match = "✓" if row["true_topic"] in row["predicted_topic"] else "~"
        print(f"  {match} [{row['predicted_topic']:25s}] {row['text'][:60]}")
