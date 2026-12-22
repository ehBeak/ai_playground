import json
from concurrent.futures import ThreadPoolExecutor

from .agents import chef_agent, critic_agent, shopper_agent
from .config import BUDGET_LIMIT, LOG_PATH, MAX_EXTRA_ITEMS
from .state import OrchestraState
from .tools import check_price


def validate_gate(critic_res: dict, buy_items: list) -> tuple:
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


def run_orchestra(ingredients: str, max_retries: int = 2) -> OrchestraState:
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
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(state.__dict__, f, ensure_ascii=False, indent=2)

    print("\n=== 최종 결과 ===")
    print(state.final_summary)
    return state


if __name__ == "__main__":
    fridge = input("냉장고 재료: ").strip() or "두부, 맥주, 염통, 간, 초콜릿 무스"
    run_orchestra(fridge)
