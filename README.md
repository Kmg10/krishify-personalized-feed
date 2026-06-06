# Krishify Personalised Feed

NLP-driven content ranking for an agricultural social platform — personalising the home feed for farmers using content signals and collaborative filtering.

## Problem

Krishify's home feed showed content in reverse-chronological order. As the platform grew, this meant users were missing highly relevant posts (crop advice, mandi prices, weather alerts for their region) because they were buried under unrelated content. Engagement and D7 retention were stagnant.

## Approach

Two-phase evolution:

**Phase 1 — Engagement Signals (heuristic ranker)**
Built a scoring function weighted by: recency, post type (video > image > text), regional relevance (state match), and engagement velocity (likes/comments in first 2 hours). Shipped in 2 weeks, measurable lift in session depth.

**Phase 2 — NLP Personalisation**
- Content representation: TF-IDF on post text (Hindi + regional language support) → topic clusters (crop type, livestock, weather, market price, agri-tips)
- User interest profile: aggregated interaction history (likes, saves, comments) → topic affinity vector
- Ranking: dot-product of user affinity × content topic vector + engagement signal blend

## Architecture

```
Post text (Hindi/regional) → TF-IDF vectoriser → Topic clusters
User interaction history   → Affinity aggregation → User vector
                                    ↓
                     Affinity score × content relevance
                                    +
                     Engagement signals (velocity, recency)
                                    ↓
                          Personalised feed ranking
```

## Files
- `heuristic_ranker.py` — Phase 1: engagement velocity + recency + regional signals
- `nlp_topic_model.py` — TF-IDF topic clustering for agricultural content
- `feed_personaliser.py` — Phase 2: user affinity vector + NLP ranking
- `requirements.txt`

> **Note:** Educational implementation using synthetic agricultural content data. No Krishify user data included.
