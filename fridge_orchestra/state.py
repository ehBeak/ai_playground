import json
import re
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class OrchestraState:
    ingredients: str
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    rounds: list = field(default_factory=list)
    tool_events: list = field(default_factory=list)
    fallback_used: bool = False
    final_summary: str = ""


def extract_json(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    payload = match.group(0) if match else cleaned
    return json.loads(payload)
