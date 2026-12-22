from __future__ import annotations
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]

MAX_EXTRA_ITEMS = 2
BUDGET_LIMIT = 5000

PRICE_TABLE = {
    "계란": 3500,
    "대파": 2000,
    "치즈": 4000,
    "김": 2500,
    "양파": 1800,
    "마늘": 2500,
    "간장": 2200,
    "설탕": 1500,
}


@dataclass
class OrchestraState:
    ingredients: str
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    rounds: list[dict] = field(default_factory=list)
    tool_events: list[dict] = field(default_factory=list)
    fallback_used: bool = False
    final_summary: str = ""


def check_inventory(ingredients_text: str, item_name: str) -> dict:
    """보유 냉장고 재료 목록에 해당 품목이 있는지 확인합니다."""
    present = item_name.lower() in ingredients_text.lower()
    return {"item": item_name, "in_fridge": present}


def check_price(item_name: str) -> dict:
    """마트 가격표에서 품목 가격을 조회합니다."""
    for k, price in PRICE_TABLE.items():
        if k in item_name:
            return {"item": item_name, "price": price, "found": True}
    return {"item": item_name, "price": 3000, "found": False}


def extract_json(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    payload = match.group(0) if match else cleaned
    return json.loads(payload)


def call_agent(
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.7,
    json_mode: bool = False,
    tools: list | None = None,
    state: OrchestraState | None = None,
    agent_name: str = "agent",
) -> str:
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
    )
    if json_mode:
        config.response_mime_type = "application/json"
    if tools:
        config.tools = tools

    last_err = None
    for model_name in MODELS:
        for retry in range(3):
            t0 = time.perf_counter()
            try:
                contents = [user_prompt]
                for _ in range(3):
                    res = client.models.generate_content(
                        model=model_name, contents=contents, config=config
                    )
                    calls = res.function_calls or []
                    if not calls:
                        elapsed = round((time.perf_counter() - t0) * 1000)
                        if state is not None:
                            state.tool_events.append({
                                "agent": agent_name,
                                "model": model_name,
                                "latency_ms": elapsed,
                                "type": "response",
                            })
                        return (res.text or "").strip()

                    contents.append(res.candidates[0].content)
                    parts = []
                    for call in calls:
                        args = dict(call.args or {})
                        if call.name == "check_price":
                            result = check_price(**args)
                        elif call.name == "check_inventory":
                            result = check_inventory(**args)
                        else:
                            result = {"error": f"unknown tool {call.name}"}
                        if state is not None:
                            state.tool_events.append({
                                "agent": agent_name,
                                "tool": call.name,
                                "args": args,
                                "result": result,
                            })
                        parts.append(types.Part.from_function_response(name=call.name, response=result))
                    contents.append(types.Content(role="user", parts=parts))
                return (res.text or "").strip()
            except ServerError as e:
                last_err = e
                time.sleep(2 ** retry)
            except ClientError as e:
                last_err = e
                if e.code == 429:
                    time.sleep(3)
                    continue
                break
    raise RuntimeError(f"{agent_name} 호출 실패: {last_err}")


def chef_agent(ingredients: str, feedback: str, state: OrchestraState, emergency: bool = False) -> str:
    if emergency:
        system = "비상 셰프다. 추가 구매 0개, 보유 재료만으로 10분 내 조리법만 써라."
    else:
        system = (
            "자취 셰프다. 15분 내외, 조리도구 최대 2개. "
            "필요하면 check_inventory로 냉장고 재고를 먼저 확인해라."
        )
    user = f"보유 재료: {ingredients}"
    if feedback:
        user += f"\n반려/수정 요구: {feedback}"
    return call_agent(
        system, user, temperature=0.7, tools=None if emergency else [check_inventory],
        state=state, agent_name="chef_emergency" if emergency else "chef",
    )


def critic_agent(ingredients: str, recipe: str, state: OrchestraState) -> dict:
    # 감점/예산은 코드가 맡고, 검수자는 안전·현실성·형식만 판단
    system = (
        "안전·현실성 검수관이다. 식중독/조리불가/극단적 조합만 REJECT해라. "
        'JSON만 출력: {"verdict":"PASS|REJECT","reason":"한 줄"}'
    )
    raw = call_agent(
        system, f"보유 재료: {ingredients}\n레시피:\n{recipe}",
        temperature=0.1, json_mode=True, state=state, agent_name="critic",
    )
    return extract_json(raw)


def shopper_agent(ingredients: str, recipe: str, state: OrchestraState) -> dict:
    system = (
        "마트 총무다. 레시피 완성을 위한 추가 구매 품목(최대 2개 권장)을 고르고 "
        "각 품목에 check_price를 호출한 뒤 JSON으로만 답해라: "
        '{"buy_items":["품목1"],"notes":"요약"}'
    )
    raw = call_agent(
        system, f"보유 재료: {ingredients}\n레시피:\n{recipe}",
        temperature=0.2, json_mode=True, tools=[check_price], state=state, agent_name="shopper",
    )
    return extract_json(raw)


def validate_gate(critic_res: dict, buy_items: list[str]) -> tuple[bool, list[str]]:
    """LLM 감이 아니라 규칙 기반 코드 게이트."""
    reasons = []
    if critic_res.get("verdict") != "PASS":
        reasons.append(f"검수 반려: {critic_res.get('reason', '사유 없음')}")

    normalized = [x.strip() for x in buy_items if x and x.strip()]
    if len(normalized) > MAX_EXTRA_ITEMS:
        reasons.append(f"추가 재료 초과({len(normalized)}개 > {MAX_EXTRA_ITEMS}개): {normalized}")

    total_cost = sum(check_price(x)["price"] for x in normalized)
    if total_cost > BUDGET_LIMIT:
        reasons.append(f"예산 초과({total_cost}원 > {BUDGET_LIMIT}원)")

    return len(reasons) == 0, reasons


def run_orchestra(ingredients: str, max_retries: int = 2):
    state = OrchestraState(ingredients=ingredients)
    feedback = ""
    recipe = ""
    plan = {"buy_items": [], "notes": ""}

    for attempt in range(1, max_retries + 2):
        print(f"[{attempt}회차] 셰프 → (병렬: 검수자, 총무) 실행 중...")
        recipe = chef_agent(ingredients, feedback, state)

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_crit = pool.submit(critic_agent, ingredients, recipe, state)
            f_shop = pool.submit(shopper_agent, ingredients, recipe, state)
            crit = f_crit.result()
            plan = f_shop.result()

        buy_items = plan.get("buy_items") or []
        ok, reasons = validate_gate(crit, buy_items)

        state.rounds.append({
            "attempt": attempt,
            "recipe": recipe,
            "critic": crit,
            "shopper": plan,
            "gate_passed": ok,
            "gate_reasons": reasons,
        })
        print(f"  -> Gate: {'PASS' if ok else 'REJECT'} | {reasons or ['기준 충족']}")

        if ok:
            break
        feedback = " / ".join(reasons)

    if not state.rounds[-1]["gate_passed"]:
        print("[Fallback] 기준 미달 -> 비상 셰프 전환")
        state.fallback_used = True
        recipe = chef_agent(ingredients, feedback, state, emergency=True)
        plan = {"buy_items": [], "notes": "비상 모드: 추가 구매 0개"}

    state.final_summary = f"레시피:\n{recipe}\n\n장보기: {plan}"
    with open("orchestra_log_v4.json", "w", encoding="utf-8") as f:
        json.dump(state.__dict__, f, ensure_ascii=False, indent=2)

    print("\n=== 최종 결과 ===")
    print(state.final_summary)


if __name__ == "__main__":
    fridge = input("냉장고 재료: ").strip() or "두부, 맥주, 염통, 간, 초콜릿 무스"
    run_orchestra(fridge)

