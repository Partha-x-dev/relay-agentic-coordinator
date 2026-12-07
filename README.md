# Relay — Agentic Trainee Project Coordinator (Scenario B)

Relay is a lightweight, auditable agentic workflow system built in plain Python, Pydantic, and local Ollama (`qwen2.5:3b`). It automates end-to-end trainee project coordination—from messy client briefs to rule-checked project plans, daily multi-source update ingestion, risk detection, mid-flight scope changes, and human-approved communications.

## Key Capabilities
- **Brief-to-Plan & Clarifying Questions**: Converts clear (`NL-01` Northstar Logistics) and ambiguous (`LH-01` Lumen Health) client briefs into structured, vendor-matched `ProjectPlan` objects and lists missing client clarifications.
- **Deterministic Rule Engine (`rules.py`)**: Validates vendor skill coverage, certification availability, batch seat capacity, schedule dead-ends, trainee-pay limits (`<= Rs 3,000` + written consent), and the `> Rs 60,000` ABC Account Lead approval gate.
- **State Machine & Uncertainty Preservation**: Enforces strict stage transitions (`Enrolled -> In training -> Training complete -> Certification -> Ready for interview -> ... -> Onboarded`, plus `Dropped` / `Not cleared`). Holds rumours and unconfirmed notes (e.g., *"Rahul not well, may skip"*, *"Riya dropped? confirm"*) in `uncertain_flags` without falsely marking absences or drops.
- **Idempotency & Fuzzy Name Matching**: Uses SHA-256 event hashing so replaying the same day changes nothing, and disambiguates vendor spellings (`Mohd Arif` -> `T07`, `Riya Sharma` vs `Riya Sarma`).
- **Mid-Flight Plan Versioning**: Handles the Day 3 Logic scope addition by archiving Plan v1, creating Plan v2, catching the 12-seat `LogicLeap` shortage vs. `CodeNest Online` (50 seats), and reopening halfway trainees back to `In training`.
- **Resilient Local LLM Client (`llm_client.py`)**: Calls local Ollama in JSON mode, validates against Pydantic schemas, retries once with validation errors, and routes unresolved/low-confidence outputs to `outputs/human_review_queue.json`.

## Project Structure
```text
relay_agent/
├── data/
│   ├── briefs/          # Client email briefs (Northstar, Lumen Health)
│   ├── reference/       # vendors.csv, vendor_batches.csv, payer_rules.md, handbook
│   ├── roster/          # trainees_NL01.csv (20 trainees)
│   └── updates/         # day1..day5 attendance, test/retest CSVs, emails, notes
├── outputs/             # Generated state, review queue, message drafts & trace logs
├── schemas.py           # Pydantic models (ClientBrief, ProjectPlan, Trainee, etc.)
├── rules.py             # Deterministic rules, state machine, cost math & risk thresholds
├── llm_client.py        # Ollama REST client with retry & human review fallback
├── agents.py            # Brief/Update Parser, Plan/Risk Reviewer, Comms Drafter
├── orchestrator.py      # End-to-end Day 1–5 runner with human approval gates
├── eval_runner.py       # 12-case automated evaluation suite
├── requirements.txt
└── README.md