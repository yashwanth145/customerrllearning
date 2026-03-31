# Customer Support Triage Pro Environment

`Customer Support Triage Pro Environment` is a production-grade OpenEnv submission for Round 1. It simulates a real customer support workflow with deterministic multi-step grading and an OpenAI-compatible baseline runner that can target Hugging Face Inference or any OpenAI-style endpoint.

## Environment Description

The environment models a support agent processing a ticket across four dependent stages:

1. Classify the issue
2. Assign priority
3. Route to the correct department
4. Generate a response

Each episode is multi-step by design. `step(action)` advances exactly one stage, updates `history`, returns shaped reward, and finishes only after the response stage.

## Real-World Motivation

Customer support teams do not resolve tickets in a single decision. They classify what went wrong, assess urgency, choose ownership, and then communicate back to the user. This environment captures that real workflow and makes it suitable for agent evaluation and training.

## OpenEnv API

The environment exposes:

- `reset()` to start a new task
- `step(action)` to advance one stage
- `state()` to retrieve the current observable state

Observation fields:

```json
{
  "ticket_text": "str",
  "customer_tier": "str",
  "previous_interactions": 0,
  "current_stage": 0,
  "history": []
}
```

Action fields:

```json
{
  "category": "",
  "priority": "",
  "department": "",
  "response": ""
}
```

Reward fields:

```json
{
  "score": 0.0,
  "feedback": ""
}
```

## Multi-Step Design

Stages:

- `0`: classification
- `1`: priority assignment
- `2`: department routing
- `3`: response generation

State tracks:

- `ticket_text`
- `customer_tier`
- `previous_interactions`
- `current_stage`
- `history`

The `history` list records prior stage decisions and feedback so later reasoning stages can use earlier context.

## Tasks

The environment includes three deterministic tasks with increasing difficulty.

### Easy

Ticket:

`hey support, i cant reset my password... the reset link keeps saying expired. pls help asap, i've tried like 3 times and im stuck out of my account`

Expected:

- Category: `account_access`
- Priority: `medium`
- Department: `technical_support`

### Medium

Ticket:

`urgent-ish: payment got deducted from my bank but the service is still not active. receipt came through, app still says free plan. this is really frustrating.`

Expected:

- Category: `billing_activation`
- Priority: `high`
- Department: `billing_support`

### Hard

Ticket:

`your latest update completely broke the app. it crashes every time i open it, you already charged me, and now some of my saved data looks gone. i'm honestly furious and need someone to fix this NOW. dont send me canned replies.`

Expected:

- Category: `product_failure_data_loss_billing`
- Priority: `critical`
- Department: `incident_response`

## Reward Shaping

The grader is deterministic and stage-aware.

- Correct category: `+0.25`
- Correct priority: `+0.25`
- Correct department: `+0.25`
- Good response: up to `+0.25`
- Wrong critical priority: `-0.2`
- Wrong department: `-0.1`
- Empty response: `-0.1`

Evaluation details:

- Lowercase normalization is applied before comparison
- Fuzzy matching uses synonym lists and keyword overlap
- Response quality uses keyword coverage, escalation cues, and empathy checks
- Stage rewards can be negative when penalties apply
- Final episode score is clamped to `0.0`–`1.0`

## Baseline Inference Contract

The baseline script is `inference.py` in the project root and uses an OpenAI-compatible client as required by the brief.

Required environment variables:

- `API_BASE_URL`: OpenAI-compatible endpoint URL
- `MODEL_NAME`: model identifier to query
- `HF_TOKEN`: token or compatible API key

Default values used by the script when not explicitly set:

- `API_BASE_URL=https://router.huggingface.co/v1`
- `MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct`

The script safely loads `.env`, forces JSON output format in the prompt, parses with `json.loads()`, and falls back to a safe default action if parsing fails.

## Local Setup

### Linux / macOS

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export HF_TOKEN="your_token_here"
python inference.py
```

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:API_BASE_URL="https://router.huggingface.co/v1"
$env:MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
$env:HF_TOKEN="your_token_here"
python inference.py
```

Example `.env`:

```env
API_BASE_URL=https://router.huggingface.co/v1
MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
HF_TOKEN=your_token_here
```

## Docker

Build and run:

```bash
docker build -t customer-support-triage-pro .
docker run --rm \
  -e API_BASE_URL=https://router.huggingface.co/v1 \
  -e MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct \
  -e HF_TOKEN=your_token_here \
  customer-support-triage-pro
```

## Hugging Face Spaces

This repo is ready for Docker-based deployment:

- Base image: `python:3.10-slim`
- Space server entrypoint: `uvicorn app:app --host 0.0.0.0 --port 7860`
- Baseline runner: `python inference.py`
- `openenv` tag is present in `openenv.yaml`
- Designed to run within the stated `2 vCPU / 8 GB RAM` constraint

For Spaces secrets, configure:

- `API_BASE_URL`
- `MODEL_NAME`
- `HF_TOKEN`

Exposed API routes:

- `GET /`
- `GET /health`
- `POST /reset`
- `GET /state`
- `POST /state`
- `POST /step`

## Example Output

```text
{
  "task_id": "easy-password-reset",
  "stage": 1,
  "reward": 0.25,
  "total_score": 0.25,
  "action": {
    "category": "account_access",
    "priority": "medium",
    "department": "technical_support",
    "response": "..."
  }
}
Completed easy-password-reset with score=0.9100
Average score: 0.8733
```

## Files

- `environment.py`: multi-step environment, typed models, deterministic grader
- `inference.py`: OpenAI-compatible baseline runner
- `openenv.yaml`: environment metadata
- `Dockerfile`: container runtime
- `requirements.txt`: runtime dependencies
