def is_available(item):
    stock_status = str(item.get("stock_status", "active")).lower()
    stock_quantity = int(item.get("stock_quantity", 0))
    return stock_status not in ["out_of_stock", "unavailable", "closed"] and stock_quantity > 0


def has_allergy_conflict(user, item):
    user_allergies = str(user.get("allergies", "")).lower().split("-")
    item_allergens = str(item.get("allergens", "")).lower().split("-")

    user_allergies = [a.strip() for a in user_allergies if a.strip()]
    item_allergens = [a.strip() for a in item_allergens if a.strip()]

    for allergy in user_allergies:
        if allergy in item_allergens:
            return True

    return False


def is_valid_item(user, item):
    return is_available(item) and not has_allergy_conflict(user, item)