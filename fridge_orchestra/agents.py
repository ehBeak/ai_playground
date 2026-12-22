import os
import time
from typing import Optional
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

from .config import MODELS
from .state import OrchestraState, extract_json
from .tools import check_inventory, check_price

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def call_agent(
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.7,
    json_mode: bool = False,
    tools: Optional[list] = None,
    state: Optional[OrchestraState] = None,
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
                        parts.append(
                            types.Part.from_function_response(name=call.name, response=result)
                        )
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


def chef_agent(
    ingredients: str, feedback: str, state: OrchestraState, emergency: bool = False
) -> str:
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
        system,
        user,
        temperature=0.7,
        tools=None if emergency else [check_inventory],
        state=state,
        agent_name="chef_emergency" if emergency else "chef",
    )


def critic_agent(ingredients: str, recipe: str, state: OrchestraState) -> dict:
    system = (
        "안전·현실성 검수관이다. 식중독/조리불가/극단적 조합만 REJECT해라. "
        'JSON만 출력: {"verdict":"PASS|REJECT","reason":"한 줄"}'
    )
    raw = call_agent(
        system,
        f"보유 재료: {ingredients}\n레시피:\n{recipe}",
        temperature=0.1,
        json_mode=True,
        state=state,
        agent_name="critic",
    )
    return extract_json(raw)


def shopper_agent(ingredients: str, recipe: str, state: OrchestraState) -> dict:
    system = (
        "마트 총무다. 레시피 완성을 위한 추가 구매 품목(최대 2개 권장)을 고르고 "
        "각 품목에 check_price를 호출한 뒤 JSON으로만 답해라: "
        '{"buy_items":["품목1"],"notes":"요약"}'
    )
    raw = call_agent(
        system,
        f"보유 재료: {ingredients}\n레시피:\n{recipe}",
        temperature=0.2,
        json_mode=True,
        tools=[check_price],
        state=state,
        agent_name="shopper",
    )
    return extract_json(raw)
