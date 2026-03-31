from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

from openai import APIError, OpenAI

from environment import CustomerSupportTriageProEnvironment, TASKS


SAFE_DEFAULT_ACTION: Dict[str, str] = {
    "category": "account_access",
    "priority": "medium",
    "department": "technical_support",
    "response": (
        "I am sorry for the trouble. We are reviewing your case now, "
        "verifying the account and escalating to support as needed."
    ),
}

DEFAULT_HF_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL_NAME = "gemini-3-flash-preview"


def build_stage_prompt(observation: Dict[str, Any]) -> str:
    stage = observation["current_stage"]
    instructions = {
        0: "Classify the issue into the best support category.",
        1: "Assign the most appropriate support priority.",
        2: "Route the ticket to the correct department.",
        3: "Write a concise, empathetic, action-oriented customer response.",
    }
    return f"""
You are operating a production customer support triage environment.

Ticket:
{observation["ticket_text"]}

Customer tier: {observation["customer_tier"]}
Previous interactions: {observation["previous_interactions"]}
Current stage number: {stage}
Stage instruction: {instructions.get(stage, "Complete the support workflow.")}

History so far:
{json.dumps(observation["history"], indent=2)}

Return ONLY valid JSON in this exact schema:
{{
  "category": "",
  "priority": "",
  "department": "",
  "response": ""
}}

Rules:
- At stage 0, focus on category.
- At stage 1, focus on priority.
- At stage 2, focus on department.
- At stage 3, focus on response.
- Still include all four keys every time.
- Do not include markdown.
""".strip()


def parse_action(text: str) -> Dict[str, str]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return SAFE_DEFAULT_ACTION.copy()
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return SAFE_DEFAULT_ACTION.copy()

    action = SAFE_DEFAULT_ACTION.copy()
    for key in action:
        value = payload.get(key, action[key])
        action[key] = value if isinstance(value, str) else action[key]
    return action


def load_dotenv_file() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_client() -> tuple[OpenAI, str]:
    load_dotenv_file()
    hf_token = os.getenv("HF_TOKEN")
    gemini_api_key = os.getenv("GEMINI_API_KEY")

    if hf_token:
        api_key = hf_token
        base_url = os.getenv("API_BASE_URL", DEFAULT_HF_BASE_URL)
    elif gemini_api_key:
        api_key = gemini_api_key
        base_url = os.getenv("API_BASE_URL", DEFAULT_GEMINI_BASE_URL)
    else:
        raise RuntimeError(
            "Set either HF_TOKEN for Hugging Face routing or GEMINI_API_KEY for Gemini OpenAI-compatible routing."
        )

    model_name = os.getenv("MODEL_NAME", os.getenv("GEMINI_MODEL", DEFAULT_MODEL_NAME))
    client = OpenAI(base_url=base_url, api_key=api_key)
    return client, model_name


def run_episode(client: OpenAI, model_name: str, task_id: str) -> float:
    env = CustomerSupportTriageProEnvironment()
    observation = env.reset(task_id=task_id)
    done = False
    final_score = 0.0

    while not done:
        prompt = build_stage_prompt(observation)
        text = "{}"
        try:
            result = client.chat.completions.create(
                model=model_name,
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a reliable customer support triage agent. "
                            "Return only valid JSON matching the requested schema."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            text = result.choices[0].message.content.strip() if result.choices else "{}"
        except APIError as exc:
            print(
                json.dumps(
                    {
                        "task_id": task_id,
                        "stage": observation["current_stage"],
                        "warning": f"LLM API request failed, using fallback action: {exc}",
                    },
                    indent=2,
                )
            )
        action = parse_action(text)
        observation, reward, done, info = env.step(action)
        final_score = info["total_score"]
        print(
            json.dumps(
                {
                    "task_id": info["task_id"],
                    "stage": observation["current_stage"],
                    "reward": reward,
                    "total_score": info["total_score"],
                    "action": action,
                },
                indent=2,
            )
        )

    return round(final_score, 4)


def main() -> None:
    client, model_name = get_client()
    scores = []
    for task in TASKS:
        score = run_episode(client, model_name, task.id)
        scores.append(score)
        print(f"Completed {task.id} with score={score:.4f}")

    average_score = sum(scores) / len(scores)
    print(f"Average score: {average_score:.4f}")


if __name__ == "__main__":
    main()
