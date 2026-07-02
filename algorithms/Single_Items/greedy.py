"""Greedy single-item önerisi — tüm menüyü tarayarak en yüksek skoru seçer."""

from core.recommendation_score import calculate_recommendation_score


def greedy_recommendation(user, menu):
    best_item = None
    best_score = -9999

    for item in menu:
        score = calculate_recommendation_score(user, item)
        if score > best_score:
            best_score = score
            best_item = item

    return best_item, best_score
