from core.filters import is_valid_item
from core.fuzzy_weights import get_fuzzy_weights


def safe_float(value, default=0.0):
    try:
        if value is None or value == "":
            return default
        return float(value)
    except:
        return default


def split_values(value):
    if value is None:
        return []

    return [
        x.strip().lower()
        for x in str(value).replace(",", "-").split("-")
        if x.strip()
    ]


def calculate_preference_score(user, item):
    liked = split_values(user.get("liked_categories", ""))
    disliked = split_values(user.get("disliked_categories", ""))

    tags = split_values(item.get("tags", ""))
    category = str(item.get("category", "")).lower()

    score = 0.50

    for like in liked:
        if like in tags or like == category:
            score += 0.18

    for dislike in disliked:
        if dislike in tags or dislike == category:
            score -= 0.22

    return max(0, min(score, 1))


def calculate_calorie_score(user, item):
    calorie_mode = str(user.get("calorie_mode", "no")).lower()

    if calorie_mode != "yes":
        return 0.70

    goal = str(user.get("goal", "")).lower()
    activity = str(user.get("activity_level", "medium")).lower()

    calories = safe_float(item.get("calories", 0))
    protein = safe_float(item.get("protein", 0))
    fat = safe_float(item.get("fat", 0))
    carbs = safe_float(item.get("carbs", 0))

    if activity == "low":
        activity_factor = 0.90
    elif activity == "high":
        activity_factor = 1.15
    else:
        activity_factor = 1.00

    adjusted_calories = calories / activity_factor

    if goal == "lose_weight":
        if adjusted_calories <= 450:
            calorie_score = 1.0
        elif adjusted_calories <= 650:
            calorie_score = 0.75
        elif adjusted_calories <= 850:
            calorie_score = 0.45
        else:
            calorie_score = 0.20

    elif goal == "maintain_weight":
        if 400 <= adjusted_calories <= 750:
            calorie_score = 1.0
        elif 300 <= adjusted_calories <= 900:
            calorie_score = 0.75
        else:
            calorie_score = 0.45

    elif goal == "gain_muscle":
        if protein >= 35:
            calorie_score = 1.0
        elif protein >= 25:
            calorie_score = 0.80
        elif protein >= 15:
            calorie_score = 0.55
        else:
            calorie_score = 0.30

    elif goal == "healthy":
        if calories <= 700 and protein >= 15 and fat <= 30:
            calorie_score = 1.0
        elif calories <= 900:
            calorie_score = 0.65
        else:
            calorie_score = 0.40

    else:
        calorie_score = 0.60

    macro_balance_score = 0.5

    if protein >= 20:
        macro_balance_score += 0.20

    if carbs <= 90:
        macro_balance_score += 0.15

    if fat <= 30:
        macro_balance_score += 0.15

    macro_balance_score = max(0, min(macro_balance_score, 1))

    return round(
        0.75 * calorie_score + 0.25 * macro_balance_score,
        3
    )


def calculate_stock_score(item):
    stock = safe_float(item.get("stock_quantity", 0))

    if stock <= 0:
        return 0.0
    elif stock >= 30:
        return 1.0
    elif stock >= 20:
        return 0.85
    elif stock >= 10:
        return 0.65
    elif stock >= 5:
        return 0.45
    else:
        return 0.25


def calculate_waste_score(item):
    stock_status = str(item.get("stock_status", "")).lower()
    stock = safe_float(item.get("stock_quantity", 0))

    if stock_status in ["out_of_stock", "unavailable", "closed"]:
        return 0.0

    if stock_status in ["high_stock", "overstock", "fazla_stok"]:
        return 1.0

    if stock >= 30:
        return 0.90
    elif stock >= 20:
        return 0.75
    elif stock >= 10:
        return 0.50
    else:
        return 0.25


def calculate_price_score(item):
    price = safe_float(item.get("price", 0))

    if price <= 100:
        return 1.0
    elif price <= 200:
        return 0.85
    elif price <= 350:
        return 0.65
    elif price <= 500:
        return 0.45
    else:
        return 0.25


def calculate_menu_ranking_score(user, item):
    preference = calculate_preference_score(user, item)
    stock = calculate_stock_score(item)

    return round(
        0.75 * preference + 0.25 * stock,
        3
    )


def calculate_fitness_components(user, item):
    if not is_valid_item(user, item):
        return {
            "valid": False,
            "preference": 0,
            "calorie_health": 0,
            "stock": 0,
            "waste": 0,
            "menu_ranking": 0,
            "price": 0,
            "fitness": -9999,
            "preference_weight": 0,
            "calorie_health_weight": 0,
            "stock_waste_weight": 0,
            "menu_ranking_weight": 0,
            "price_weight": 0
        }

    preference = calculate_preference_score(user, item)
    calorie_health = calculate_calorie_score(user, item)
    stock = calculate_stock_score(item)
    waste = calculate_waste_score(item)
    menu_ranking = calculate_menu_ranking_score(user, item)
    price = calculate_price_score(item)

    stock_waste = 0.55 * stock + 0.45 * waste

    weights = get_fuzzy_weights(user, item)

    fitness = (
        weights["preference"] * preference +
        weights["calorie_health"] * calorie_health +
        weights["stock_waste"] * stock_waste +
        weights["menu_ranking"] * menu_ranking +
        weights["price"] * price
    )

    return {
        "valid": True,
        "preference": round(preference, 3),
        "calorie_health": round(calorie_health, 3),
        "stock": round(stock, 3),
        "waste": round(waste, 3),
        "menu_ranking": round(menu_ranking, 3),
        "price": round(price, 3),
        "fitness": round(fitness * 100, 2),
        "preference_weight": round(weights["preference"], 3),
        "calorie_health_weight": round(weights["calorie_health"], 3),
        "stock_waste_weight": round(weights["stock_waste"], 3),
        "menu_ranking_weight": round(weights["menu_ranking"], 3),
        "price_weight": round(weights["price"], 3)
    }


def calculate_fitness(user, item):
    """Tekil ürün skoru — merkezi recommendation_score ile aynı."""
    from core.recommendation_score import calculate_recommendation_score
    return calculate_recommendation_score(user, item)


def calculate_combination_fitness(user, combination):
    """Menü kombinasyonu skoru — merkezi recommendation_score."""
    from core.recommendation_score import calculate_recommendation_score
    return calculate_recommendation_score(user, combination)