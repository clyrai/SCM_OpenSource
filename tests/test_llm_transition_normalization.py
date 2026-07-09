"""Regression tests for active-memory handling of explicit state changes."""

from src.llm import _normalize_transition_concepts


def test_transition_normalization_discards_former_values_and_keeps_current_state():
    concepts = _normalize_transition_concepts(
        [
            {"type": "person", "description": "Pat", "novelty": 0.2, "emotional": 0.0, "task_relevance": 0.7},
            {"type": "event", "description": "Switched from payments team to fraud team", "novelty": 0.9, "emotional": 0.1, "task_relevance": 0.9},
            {"type": "abstract", "description": "Fraud team assignment", "novelty": 0.8, "emotional": 0.0, "task_relevance": 0.8},
            {"type": "abstract", "description": "Payments team prior assignment", "novelty": 0.8, "emotional": 0.0, "task_relevance": 0.7},
        ],
        "Pat switched from the payments team to the fraud team.",
    )

    descriptions = [concept["description"].lower() for concept in concepts]
    assert all("payments" not in description for description in descriptions)
    current = next(concept for concept in concepts if "fraud" in concept["description"].lower())
    assert current["type"] == "fact"
