from __future__ import annotations

import argparse
import json
from pathlib import Path

from agents import (
    agent1_parse_brief_to_plan,
    agent1_parse_daily_updates,
    agent2_apply_day3_logic_change,
    agent2_apply_updates_and_review,
    agent3_draft_communications,
)
from rules import (
    calculate_costs_by_payer,
    load_roster,
    load_vendor_batches,
    load_vendors,
)
from schemas import (
    ApprovalDecision,
    ProjectState,
    TraceEntry,
)

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")


def prompt_human_approval(prompt_text: str, auto_approve: bool) -> bool:
    if auto_approve:
        return True
    try:
        ans = input(f"{prompt_text} [y/n]: ").strip().lower()
        return ans in {"y", "yes"}
    except EOFError:
        return True


def save_outputs(state: ProjectState, brief_b_payload: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "project_state.json").write_text(
        state.model_dump_json(indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "human_review_queue.json").write_text(
        json.dumps([r.model_dump() for r in state.review_queue], indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "message_drafts.json").write_text(
        json.dumps([m.model_dump() for m in state.message_drafts], indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "trace_log.json").write_text(
        json.dumps([t.model_dump() for t in state.trace], indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "brief_B_lumen_draft.json").write_text(
        json.dumps(brief_b_payload, indent=2), encoding="utf-8"
    )


def run_pipeline(auto_approve: bool = False) -> ProjectState:
    vendors = load_vendors(DATA_DIR / "reference" / "vendors.csv")
    batches = load_vendor_batches(DATA_DIR / "reference" / "vendor_batches.csv")
    trainees = load_roster(DATA_DIR / "roster" / "trainees_NL01.csv")

    # 1. Brief A (Northstar Logistics -> NL-01)
    brief_a_text = (DATA_DIR / "briefs" / "brief_A_northstar.txt").read_text(encoding="utf-8")
    brief_a, plan_v1, rev_1, tr_1 = agent1_parse_brief_to_plan(
        brief_text=brief_a_text,
        project_code="NL-01",
        vendors=vendors,
        batches=batches,
        trainees=trainees,
        source_file="brief_A_northstar.txt",
    )

    print("\n=== DRAFT PLAN v1 (NL-01) ===")
    for tr in plan_v1.tracks:
        print(f" - {tr.skill}: {tr.vendor_name} ({tr.batch_code}) | Payer: {tr.payer} | Cert: {tr.certification_required}")
    if plan_v1.rule_findings:
        print("Rule Findings:", plan_v1.rule_findings)

    approved = prompt_human_approval("Approve Plan v1 to go live?", auto_approve)
    if not approved:
        raise SystemExit("Plan v1 rejected by human reviewer. Halting before go-live.")

    plan_v1.status = "approved"
    state = ProjectState(
        project_code="NL-01",
        active_plan=plan_v1,
        trainees=trainees,
        review_queue=rev_1,
        trace=tr_1 + [
            TraceEntry(
                step="plan_approval",
                actor="human",
                action="approve_plan_v1",
                details="Coordinator / Account Lead approved Plan v1 for go-live.",
            )
        ],
        approvals=[
            ApprovalDecision(
                target_type="plan",
                target_id="NL-01_v1",
                approved=True,
                reviewer="Vikram Sethi / Neha Kapoor",
            )
        ],
    )

    # 2. Run Days 1 to 5 in order
    updates_root = DATA_DIR / "updates"
    for day_num in range(1, 6):
        day_label = f"day{day_num}"
        if day_label in state.processed_days:
            continue

        matches = sorted(updates_root.glob(f"day{day_num}*")) if updates_root.exists() else []
        if matches:
            events, rev_d, tr_d1 = agent1_parse_daily_updates(matches[0], day_label, state.trainees, batches)
            state.review_queue.extend(rev_d)
            state.trace.extend(tr_d1)
            alerts, tr_d2 = agent2_apply_updates_and_review(state, events, day_label)
            state.trace.extend(tr_d2)
        else:
            alerts = []

        # Day 3 mid-flight change: client adds Logic training
        if day_num == 3:
            # First test V2 (LogicLeap, 12 seats) vs V4 (CodeNest Online, 50 seats) via rules
            plan_v2, impact, tr_sc = agent2_apply_day3_logic_change(
                state, vendors, batches, payer="ABC", prefer_vendor_id="V4"
            )
            state.trace.extend(tr_sc)
            print(f"\n=== DAY 3 SCOPE CHANGE -> PLAN v{plan_v2.version} ===")
            print("Findings:", plan_v2.rule_findings)
            print("Halfway trainees reopened to In training:", len(impact["reopened_to_in_training"]))
            if plan_v2.requires_account_lead_approval:
                ok_v2 = prompt_human_approval(
                    "Vikram Sethi (Account Lead): Approve Plan v2 (> Rs 60k ABC spend)?",
                    auto_approve,
                )
                plan_v2.status = "approved" if ok_v2 else "draft"

        drafts, rev_m, tr_m = agent3_draft_communications(
            state, day_label, alerts, brief_a.contact_email
        )
        state.review_queue.extend(rev_m)
        state.trace.extend(tr_m)

        for d in drafts:
            ok_msg = prompt_human_approval(
                f"[{day_label}] Approve {d.recipient_type} message to {d.recipient_name} ({d.subject})?",
                auto_approve,
            )
            d.approval_status = "approved" if ok_msg else "rejected"
            state.approvals.append(
                ApprovalDecision(
                    target_type="message",
                    target_id=d.draft_id,
                    approved=ok_msg,
                    reviewer="Neha Kapoor",
                )
            )

        state.processed_days.append(day_label)

    # 3. Separately draft Brief B (Lumen Health) + clarifying questions
    brief_b_path = DATA_DIR / "briefs" / "brief_B_lumen.txt"
    brief_b_payload: dict = {}
    if brief_b_path.exists():
        brief_b_text = brief_b_path.read_text(encoding="utf-8")
        brief_b, plan_b, _, _ = agent1_parse_brief_to_plan(
            brief_text=brief_b_text,
            project_code="LH-01",
            vendors=vendors,
            batches=batches,
            trainees={},
            source_file="brief_B_lumen.txt",
        )
        brief_b_payload = {
            "brief": brief_b.model_dump(),
            "draft_plan": plan_b.model_dump(),
            "clarifying_questions": plan_b.clarifying_questions,
        }

    save_outputs(state, brief_b_payload)
    print_final_summary(state)
    return state


def print_final_summary(state: ProjectState) -> None:
    print("\n================ FINAL DAY 5 SUMMARY (NL-01) ================")
    print(f"Active Plan Version: v{state.active_plan.version} ({state.active_plan.status})")

    by_stage: dict[str, list[str]] = {}
    for t in state.trainees.values():
        by_stage.setdefault(t.stage.value, []).append(f"{t.trainee_id}:{t.full_name}")

    print("\n1. Trainees per stage:")
    for stage, names in by_stage.items():
        print(f"   - {stage} ({len(names)}): {', '.join(names[:6])}{'...' if len(names) > 6 else ''}")

    print("\n2. Stuck / At-Risk / Unconfirmed:")
    seen = set()
    for a in state.alerts:
        key = (a.trainee_id, a.reason)
        if key not in seen:
            seen.add(key)
            print(f"   - [{a.severity.upper()}] {a.trainee_id or 'PROJECT'}: {a.reason}")

    print("\n3. Cost by Payer (INR):")
    costs = calculate_costs_by_payer(state.active_plan, state.trainees)
    for payer, data in costs.items():
        print(
            f"   - {payer}: Tuition Rs {data['tuition_inr']:,} + "
            f"Certification Rs {data['certification_inr']:,} = Total Rs {data['total_inr']:,}"
        )
    print(f"\nHuman Review Queue items: {len(state.review_queue)} | Outputs saved to ./outputs/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto-approve", action="store_true", help="Auto-approve human gates for demo/testing")
    args = parser.parse_args()
    run_pipeline(auto_approve=args.auto_approve)