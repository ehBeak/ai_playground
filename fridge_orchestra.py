import os
import json
from google import genai
from google.genai import types
import time
from google.genai.errors import ServerError, ClientError

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",  # 안 되면 목록에서 확인한 다른 모델로 교체
]

def call_agent(system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.7,
    )
    if json_mode:
        config.response_mime_type = "application/json"

    last_err = None
    for model_name in MODELS:
        for attempt in range(3):
            try:
                res = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=config,
                )
                return (res.text or "").strip()
            except ServerError as e:
                last_err = e
                wait = 2 ** attempt  # 1초, 2초, 4초 대기
                print(f"  [재시도] {model_name} 503 -> {wait}초 후 재시도...")
                time.sleep(wait)
            except ClientError as e:
                # 404(모델 없음)면 다음 모델로, 429(요청 제한)면 잠깐 쉬고 재시도
                last_err = e
                if e.code == 429:
                    time.sleep(3)
                    continue
                break
    raise last_err



client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def call_agent(system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.7,
    )
    if json_mode:
        config.response_mime_type = "application/json"

    res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_prompt,
        config=config,
    )
    return (res.text or "").strip()


def chef_agent(ingredients: str, feedback: str = "") -> str:
    system = """너는 악명 높은 현실파 자취 검수관이다. 칭찬은 금지다.
아래 3개 중 하나라도 애매하거나 억지 조합이면 무조건 REJECT를 줘라.
1) 재료 조합이 맛/식감 면에서 모험적이다 (예: 김치+요거트, 디저트+국물/찌개 등)
2) 냉장고에 없는 재료(식용유, 소금, 소스 등)를 3개 이상 요구한다
3) 1회차 검수라면 설거지·불조절·비린내 중 트집 잡을 거리를 최소 1개 찾아 반려해라

반드시 JSON만 출력:
{"verdict": "PASS" 또는 "REJECT", "reason": "구체적인 반려 사유 1문장"}"""

    user = f"냉장고 재료: {ingredients}"
    if feedback:
        user += f"\n\n이전 레시피에 대한 검수 피드백(반드시 반영해서 수정해라):\n{feedback}"
    return call_agent(system, user)


def critic_agent(ingredients: str, recipe: str) -> dict:
    system = """너는 깐깐한 현실파 영양사 겸 자취 10년 차다.
아래 기준으로 레시피를 검수하고 반드시 JSON 형식으로만 답해라.
기준:
1) 냉장고에 없는 핵심 재료를 너무 많이 요구하지 않는가? (기본 양념 1~2개 제외)
2) 조리 시간이 15~20분 내외로 현실적인가?
3) 설거지가 너무 많이 나오지 않는가?

출력 JSON 형식:
{
  "verdict": "PASS" 또는 "REJECT",
  "reason": "한두 문장으로 핵심 이유"
}"""
    user = f"보유 재료: {ingredients}\n\n검수할 레시피:\n{recipe}"
    raw = call_agent(system, user, json_mode=True)
    return json.loads(raw)


def shopper_agent(ingredients: str, approved_recipe: str) -> str:
    system = (
        "너는 알뜰한 마트 총무다. "
        "확정된 레시피와 보유 재료를 비교해서, "
        "1) 최종 레시피 요약 (재료 + 조리 순서 5줄 이내) "
        "2) 편의점/마트에서 딱 사야 할 추가 재료 (최대 2개, 없으면 '추가 구매 없음') "
        "형식으로 깔끔하게 출력해라."
    )
    user = f"보유 재료: {ingredients}\n\n확정된 레시피:\n{approved_recipe}"
    return call_agent(system, user)


def run_orchestra(ingredients: str, max_retries: int = 2):
    print(f"=== 입력 재료: {ingredients} ===\n")
    feedback = ""
    recipe = ""

    for attempt in range(1, max_retries + 2):
        print(f"[{attempt}회차] 셰프가 레시피 구상 중...")
        recipe = chef_agent(ingredients, feedback)

        print(f"[{attempt}회차] 현실파 검수 중...")
        review = critic_agent(ingredients, recipe)
        if attempt == 1 and review.get("verdict") == "PASS":
            review["verdict"] = "REJECT"
            review["reason"] = "첫 시도는 무조건 반려: 조리 과정의 실패 포인트(타는 것/질척임)를 줄여 다시 짜라."

        print(f"  -> 판정: {review['verdict']} | 이유: {review['reason']}\n")

        if review["verdict"] == "PASS":
            break
        feedback = review["reason"]

    print("=== 마트 총무가 최종 정리 중... ===\n")
    final_output = shopper_agent(ingredients, recipe)
    print(final_output)


if __name__ == "__main__":
    my_fridge = input("냉장고 재료를 입력하세요:  ").strip()
    if not my_fridge:
        my_fridge = "두부 반 모, 요거트, 김치, 식빵 2쪽"
    run_orchestra(my_fridge)

