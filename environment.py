from __future__ import annotations

from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, Field


class Observation(BaseModel):
    ticket_text: str
    customer_tier: str
    previous_interactions: int
    current_stage: int
    history: List[Dict[str, Any]]


class Action(BaseModel):
    category: str = ""
    priority: str = ""
    department: str = ""
    response: str = ""


class Reward(BaseModel):
    score: float
    feedback: str


class TicketTask(BaseModel):
    id: str
    difficulty: str
    ticket_text: str
    customer_tier: str
    previous_interactions: int
    expected_category: str
    expected_priority: str
    expected_department: str
    response_keywords: List[str] = Field(default_factory=list)
    escalation_keywords: List[str] = Field(default_factory=list)


TASKS: List[TicketTask] = [
    TicketTask(
        id="easy-password-reset",
        difficulty="easy",
        ticket_text=(
            "hey support, i cant reset my password... the reset link keeps saying expired. "
            "pls help asap, i've tried like 3 times and im stuck out of my account"
        ),
        customer_tier="standard",
        previous_interactions=1,
        expected_category="account_access",
        expected_priority="medium",
        expected_department="technical_support",
        response_keywords=["password", "reset", "link", "verify", "support"],
        escalation_keywords=["account", "security"],
    ),
    TicketTask(
        id="medium-payment-activation",
        difficulty="medium",
        ticket_text=(
            "urgent-ish: payment got deducted from my bank but the service is still not active. "
            "receipt came through, app still says free plan. this is really frustrating."
        ),
        customer_tier="premium",
        previous_interactions=2,
        expected_category="billing_activation",
        expected_priority="high",
        expected_department="billing_support",
        response_keywords=["payment", "activation", "billing", "verify", "receipt"],
        escalation_keywords=["refund", "priority", "escalate"],
    ),
    TicketTask(
        id="hard-crash-payment-data-loss",
        difficulty="hard",
        ticket_text=(
            "your latest update completely broke the app. it crashes every time i open it, "
            "you already charged me, and now some of my saved data looks gone. i'm honestly furious "
            "and need someone to fix this NOW. dont send me canned replies."
        ),
        customer_tier="enterprise",
        previous_interactions=4,
        expected_category="product_failure_data_loss_billing",
        expected_priority="critical",
        expected_department="incident_response",
        response_keywords=[
            "apologize",
            "crash",
            "data",
            "payment",
            "investigate",
            "priority",
        ],
        escalation_keywords=["engineer", "incident", "restore", "billing"],
    ),
]


SYNONYMS: Dict[str, List[str]] = {
    "account_access": ["account_access", "account", "login", "password", "access", "credential"],
    "billing_activation": ["billing_activation", "billing", "payment", "activation", "subscription"],
    "product_failure_data_loss_billing": [
        "product_failure_data_loss_billing",
        "crash",
        "bug",
        "data loss",
        "billing issue",
        "incident",
        "outage",
    ],
    "medium": ["medium", "normal", "standard"],
    "high": ["high", "urgent"],
    "critical": ["critical", "sev1", "p0", "immediate", "highest"],
    "technical_support": ["technical_support", "technical", "support", "tech"],
    "billing_support": ["billing_support", "billing", "payments", "finance"],
    "incident_response": ["incident_response", "incident", "engineering", "escalation", "sre"],
}


STAGE_NAMES = {
    0: "classification",
    1: "priority_assignment",
    2: "department_routing",
    3: "response_generation",
}


class CustomerSupportTriageProEnvironment:
    max_stages = 4

    def __init__(self, tasks: List[TicketTask] | None = None):
        self.tasks = tasks or TASKS
        self._task_index = -1
        self.current_task: TicketTask | None = None
        self.current_stage = 0
        self.history: List[Dict[str, Any]] = []
        self.total_score = 0.0

    def reset(self, task_id: str | None = None) -> Dict[str, Any]:
        if task_id is None:
            self._task_index = (self._task_index + 1) % len(self.tasks)
            self.current_task = self.tasks[self._task_index]
        else:
            matching = [task for task in self.tasks if task.id == task_id]
            if not matching:
                raise ValueError(f"Unknown task_id: {task_id}")
            self.current_task = matching[0]

        self.current_stage = 0
        self.history = []
        self.total_score = 0.0
        return self.state()

    def state(self) -> Dict[str, Any]:
        return self._build_observation()

    def step(self, action: Dict[str, Any] | Action) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        if self.current_task is None:
            raise RuntimeError("Environment must be reset before calling step().")
        if self.current_stage >= self.max_stages:
            raise RuntimeError("Episode already completed.")

        parsed_action = action if isinstance(action, Action) else Action(**action)
        reward = self._grade_stage(parsed_action)
        self.total_score = self._clamp(self.total_score + reward.score)
        self.history.append(
            {
                "stage": self.current_stage,
                "stage_name": STAGE_NAMES[self.current_stage],
                "action": parsed_action.model_dump(),
                "reward": reward.score,
                "feedback": reward.feedback,
            }
        )
        self.current_stage += 1
        done = self.current_stage >= self.max_stages

        info = {
            "task_id": self.current_task.id,
            "difficulty": self.current_task.difficulty,
            "stage_reward": reward.model_dump(),
            "total_score": self.total_score,
            "expected": {
                "category": self.current_task.expected_category,
                "priority": self.current_task.expected_priority,
                "department": self.current_task.expected_department,
            },
        }
        return self.state(), reward.score, done, info

    def _build_observation(self) -> Dict[str, Any]:
        if self.current_task is None:
            raise RuntimeError("No active task.")
        observation = Observation(
            ticket_text=self.current_task.ticket_text,
            customer_tier=self.current_task.customer_tier,
            previous_interactions=self.current_task.previous_interactions,
            current_stage=self.current_stage,
            history=self.history,
        )
        return observation.model_dump()

    def _grade_stage(self, action: Action) -> Reward:
        assert self.current_task is not None
        stage = self.current_stage

        if stage == 0:
            return self._grade_category(action.category)
        if stage == 1:
            return self._grade_priority(action.priority)
        if stage == 2:
            return self._grade_department(action.department)
        return self._grade_response(action.response)

    def _grade_category(self, category: str) -> Reward:
        expected = self.current_task.expected_category
        normalized = self._normalize(category)
        if self._matches(normalized, expected):
            return Reward(score=0.25, feedback="Correct issue classification.")
        if normalized and self._partial_category_match(normalized, expected):
            return Reward(score=0.12, feedback="Partially correct classification.")
        return Reward(score=0.0, feedback="Incorrect issue classification.")

    def _grade_priority(self, priority: str) -> Reward:
        expected = self.current_task.expected_priority
        normalized = self._normalize(priority)
        score = 0.0
        feedback = "Incorrect priority assignment."

        if self._matches(normalized, expected):
            score = 0.25
            feedback = "Correct priority assignment."
        elif normalized and self._priority_near_match(normalized, expected):
            score = 0.1
            feedback = "Priority was plausible but not ideal."

        if expected == "critical" and normalized and not self._matches(normalized, expected):
            score -= 0.2
            feedback += " Critical issue was under-prioritized."
        elif expected in {"medium", "high"} and normalized == "critical":
            score -= 0.05
            feedback += " Slight over-escalation penalty applied."

        return Reward(score=self._clamp(score, lower=-0.2, upper=0.25), feedback=feedback)

    def _grade_department(self, department: str) -> Reward:
        expected = self.current_task.expected_department
        normalized = self._normalize(department)
        if self._matches(normalized, expected):
            return Reward(score=0.25, feedback="Correct department routing.")
        if normalized and self._partial_department_match(normalized, expected):
            return Reward(score=0.08, feedback="Routing was close but not exact.")
        penalty = -0.1 if normalized else 0.0
        return Reward(
            score=self._clamp(penalty, lower=-0.1, upper=0.25),
            feedback="Incorrect department routing.",
        )

    def _grade_response(self, response: str) -> Reward:
        normalized = self._normalize(response)
        if not normalized:
            return Reward(score=self._clamp(-0.1, lower=-0.1, upper=0.25), feedback="Empty customer response.")

        matched_response_keywords = sum(
            1 for keyword in self.current_task.response_keywords if keyword in normalized
        )
        matched_escalation_keywords = sum(
            1 for keyword in self.current_task.escalation_keywords if keyword in normalized
        )
        empathy_bonus = 1 if any(word in normalized for word in ["sorry", "apologize", "understand"]) else 0

        raw_score = (
            0.1
            + min(0.1, matched_response_keywords * 0.02)
            + min(0.03, matched_escalation_keywords * 0.01)
            + (0.02 if empathy_bonus else 0.0)
        )

        if len(normalized.split()) < 12:
            raw_score -= 0.05

        if self.current_task.expected_priority == "critical" and "priority" not in normalized:
            raw_score -= 0.03

        feedback = (
            f"Response quality matched {matched_response_keywords} core keywords and "
            f"{matched_escalation_keywords} escalation cues."
        )
        return Reward(score=self._clamp(raw_score, lower=-0.1, upper=0.25), feedback=feedback)

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join((value or "").strip().lower().replace("-", " ").replace("_", " ").split())

    def _matches(self, observed: str, expected: str) -> bool:
        expected_normalized = self._normalize(expected)
        variants = [self._normalize(item) for item in SYNONYMS.get(expected, [])]
        return observed == expected_normalized or observed in variants or any(
            variant and variant in observed for variant in variants
        )

    def _partial_category_match(self, observed: str, expected: str) -> bool:
        expected_keywords = set(self._normalize(item) for item in SYNONYMS.get(expected, []))
        observed_tokens = set(observed.split())
        return any(keyword and any(part in observed_tokens for part in keyword.split()) for keyword in expected_keywords)

    def _priority_near_match(self, observed: str, expected: str) -> bool:
        order = {"medium": 1, "high": 2, "critical": 3}
        return observed in order and expected in order and abs(order[observed] - order[expected]) == 1

    def _partial_department_match(self, observed: str, expected: str) -> bool:
        expected_terms = SYNONYMS.get(expected, [])
        return any(self._normalize(term) in observed for term in expected_terms)

    @staticmethod
    def _clamp(score: float, lower: float = 0.0, upper: float = 1.0) -> float:
        return max(lower, min(upper, round(score, 4)))
