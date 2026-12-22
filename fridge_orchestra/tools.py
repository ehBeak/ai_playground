from .config import PRICE_TABLE


def check_inventory(ingredients_text: str, item_name: str) -> dict:
    """보유 냉장고 재료 목록에 해당 품목이 있는지 확인합니다."""
    present = item_name.lower() in ingredients_text.lower()
    return {"item": item_name, "in_fridge": present}


def check_price(item_name: str) -> dict:
    """마트 가격표에서 품목 가격을 조회합니다."""
    for key, price in PRICE_TABLE.items():
        if key in item_name:
            return {"item": item_name, "price": price, "found": True}
    return {"item": item_name, "price": 3000, "found": False}
