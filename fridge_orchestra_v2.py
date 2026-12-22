import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]

# 1) 파이썬이 직접 들고 있는 가짜 마트 가격표(도구/Tool 역할)
PRICE_TABLE = {
    "계란": 3500,
    "대파": 2000,
    "치즈": 4000,
    "김": 2500,
    "양파": 1800,
    "마늘": 2500,
}
BUDGET_LIMIT = 5000


def calc_shopping_cost(items: list[str]) -> dict:
    total = 0
    matched = []
    for item in items:
        for key, price in PRICE_TABLE.items():
            if key in item:
                total += price
                matched.append(f"{item}({price}원)")
                break
        else:
            total += 3000  # 가격표에 없으면 기본 3,000원 추정
            matched.append(f"{item}(3000원 추정)")
    return {"total": total, "items": matched, "over_budget": total > BUDGET_LIMIT}


def extract_json(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    return json.loads(cleaned)


def call_agent(system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    config = types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.7)
    if json_mode:
        config.response_mime_type = "application/json"

    last_err = None
    for model_name in MODELS:
        for attempt in range(3):
            try:
                res = client.models.generate_content(
                    model=model_name, contents=user_prompt, config=config
                )
                return (res.text or "").strip()
            except ServerError as e:
                last_err = e
                time.sleep(2 ** attempt)
            except ClientError as e:
                last_err = e
                if e.code == 429:
                    time.sleep(3)
                    continue
                break
    raise last_err


def chef_agent(ingredients: str, feedback: str = "") -> str:
    system = "너는 자취 요리 셰프다. 15분 내외, 조리도구 최대 2개로 레시피 1개를 써라."
    user = f"재료: {ingredients}"
    if feedback:
        user += f"\n수정할 점:\n{feedback}"
    return call_agent(system, user)


def nutrition_critic(ingredients: str, recipe: str) -> dict:
    system = (
        "너는 영양 검수관이다. 조합과 조리 현실성만 보고 JSON으로만 답해라: "
        '{"verdict":"PASS|REJECT","reason":"한 줄"}'
    )
    raw = call_agent(system, f"재료: {ingredients}\n레시피:\n{recipe}", json_mode=True)
    return extract_json(raw)


def budget_critic(ingredients: str, recipe: str) -> dict:
    system = (
        f"너는 예산 검수관이다. 추가 구매가 {BUDGET_LIMIT}원 넘을 것 같으면 REJECT해라. "
        'JSON으로만 답해라: {"verdict":"PASS|REJECT","reason":"한 줄","buy_items":["품목1"]}'
    )
    raw = call_agent(system, f"재료: {ingredients}\n레시피:\n{recipe}", json_mode=True)
    return extract_json(raw)


def shopper_agent(ingredients: str, recipe: str, cost_info: dict) -> str:
    system = "너는 마트 총무다. 최종 레시피 요약(5줄 이내)과 계산된 장보기 금액을 정리해라."
    user = f"재료: {ingredients}\n레시피:\n{recipe}\n예산 계산 결과: {cost_info}"
    return call_agent(system, user)


def run_orchestra(ingredients: str, max_retries: int = 2):
    feedback = ""
    recipe = ""
    cost_info = {"total": 0, "items": [], "over_budget": False}

    for attempt in range(1, max_retries + 2):
        print(f"[{attempt}회차] 셰프 작성 중...")
        recipe = chef_agent(ingredients, feedback)
        time.sleep(1.5)

        print(f"[{attempt}회차] 영양 + 예산 검수관 동시 투입...")
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_nut = pool.submit(nutrition_critic, ingredients, recipe)
            f_bud = pool.submit(budget_critic, ingredients, recipe)
            nut = f_nut.result()
            bud = f_bud.result()

        # 파이썬 코드가 직접 가격 계산(LLM 계산 실수 방지)
        items_to_check = bud.get("buy_items") or ["간장", "설탕", "마늘"]
        cost_info = calc_shopping_cost(bud.get("buy_items", []))
        code_budget_ok = not cost_info["over_budget"]

        print(f"  - 영양: {nut.get('verdict')} ({nut.get('reason')})")
        print(f"  - 예산(AI): {bud.get('verdict')} | 예산(코드계산): {cost_info['total']}원 (OK={code_budget_ok})")

        if nut.get("verdict") == "PASS" and bud.get("verdict") == "PASS" and code_budget_ok:
            break

        feedback = (
            f"영양 피드백: {nut.get('reason')} / "
            f"예산 피드백: {bud.get('reason')} / "
            f"코드 계산 총액 {cost_info['total']}원 (한도 {BUDGET_LIMIT}원)"
        )
        time.sleep(1.5)

    print("\n=== 최종 정리 ===")
    print(shopper_agent(ingredients, recipe, cost_info))


if __name__ == "__main__":
    fridge = input("냉장고 재료: ").strip() or "두부 반 모, 요거트, 김치, 식빵 2쪽"
    run_orchestra(fridge)

