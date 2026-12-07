from __future__ import annotations

from unittest.mock import patch
from pathlib import Path

from agents import (
    agent1_parse_daily_updates,
    agent2_apply_day3_logic_change,
)
from llm_client import call_local_llm
from rules import (
    apply_update_event,
    calculate_costs_by_payer,
    check_plan_rules,
    detect_stuck_and_at_risk,
    load_roster,
    load_vendor_batches,
    load_vendors,
    match_trainee,
    transition_trainee_stage,
)
from schemas import (
    AllowedStage,
    ProjectPlan,
    ProjectState,
    TrainingTrack,
    UpdateEvent,
)

DATA_DIR = Path("data")


def _base_state() -> tuple[ProjectState, list[dict], list[dict]]:
    vendors = load_vendors(DATA_DIR / "reference" / "vendors.csv")
    batches = load_vendor_batches(DATA_DIR / "reference" / "vendor_batches.csv")
    trainees = load_roster(DATA_DIR / "roster" / "trainees_NL01.csv")

    plan = ProjectPlan(
        project_code="NL-01",
        version=1,
        client_name="Northstar Logistics",
        status="approved",
        work_mode="on-site",
        location="Kolkata",
        headcount=20,
        tracks=[
            TrainingTrack(
                track_id="V1_Computer",
                skill="Computer",
                vendor_id="V1",
                vendor_name="SkillCraft Academy",
                batch_code="SC-C-46",
                mode="classroom",
                city="Kolkata",
                payer="client",
                certification_required=True,
                fee_per_trainee_inr=4000,
                certification_fee_inr=1500,
                seats_available=25,
                start_date="2026-11-16",
                end_date="2026-11-20",
                test_date="2026-11-20",
                cert_exam_date="2026-11-25",
            ),
            TrainingTrack(
                track_id="V3_Business",
                skill="Business",
                vendor_id="V3",
                vendor_name="BizTalk Trainers",
                batch_code="BT-B-46",
                mode="classroom",
                city="Kolkata",
                payer="ABC",
                certification_required=False,
                fee_per_trainee_inr=2000,
                certification_fee_inr=0,
                seats_available=30,
                start_date="2026-11-16",
                end_date="2026-11-18",
                test_date="2026-11-18",
            ),
        ],
    )
    state = ProjectState(project_code="NL-01", active_plan=plan, trainees=trainees)
    return state, vendors, batches


def test_01_normal_pass_transition() -> tuple[bool, str]:
    state, _, _ = _base_state()
    ev = UpdateEvent(
        event_id="e1", day_label="day5", event_type="test_result",
        matched_trainee_id="T01", skill="Computer", status_or_value="82", score=82,
    )
    ok, _ = apply_update_event(state, ev)
    passed = ok and state.trainees["T01"].track_progress["Computer"].test_passed
    return passed, "T01 marked passed in Computer"


def test_02_uncertain_note_not_absent() -> tuple[bool, str]:
    state, _, _ = _base_state()
    ev = UpdateEvent(
        event_id="e2", day_label="day2", event_type="uncertain_note",
        matched_trainee_id="T06", skill="Computer", is_uncertain=True,
        evidence="Rahul not well, may skip",
    )
    apply_update_event(state, ev)
    tp = state.trainees["T06"].track_progress.get("Computer")
    passed = (tp is None or tp.sessions_held == 0) and len(state.trainees["T06"].uncertain_flags) == 1
    return passed, "Uncertain note held in uncertain_flags without marking absence"


def test_03_rumour_drop_blocked() -> tuple[bool, str]:
    state, _, _ = _base_state()
    ev = UpdateEvent(
        event_id="e3", day_label="day2", event_type="uncertain_note",
        matched_trainee_id="T02", is_uncertain=True, evidence="Riya dropped? confirm",
    )
    apply_update_event(state, ev)
    ok_direct, _ = transition_trainee_stage(state.trainees["T02"], AllowedStage.DROPPED, confirmed_drop=False)
    passed = state.trainees["T02"].stage != AllowedStage.DROPPED and not ok_direct
    return passed, "Rumour did not mark Dropped; unconfirmed drop blocked"


def test_04_written_drop_allowed() -> tuple[bool, str]:
    state, _, _ = _base_state()
    ev = UpdateEvent(
        event_id="e4", day_label="day5", event_type="drop_written",
        matched_trainee_id="T02", evidence="Please remove my name from the training.",
    )
    apply_update_event(state, ev)
    return state.trainees["T02"].stage == AllowedStage.DROPPED, "Written email drop moved T02 -> Dropped"


def test_05_name_matching_and_riya_disambiguation() -> tuple[bool, str]:
    state, _, _ = _base_state()
    t_sharma, _ = match_trainee("Riya Sharma", state.trainees)
    t_sarma, _ = match_trainee("Riya Sarma", state.trainees)
    t_arif, _ = match_trainee("Mohd Arif", state.trainees)
    t_debasish, _ = match_trainee("Debashis Mondal", state.trainees)
    passed = (t_sharma == "T02" and t_sarma == "T11" and t_arif == "T07" and t_debasish == "T09")
    return passed, f"Matched T02={t_sharma}, T11={t_sarma}, T07={t_arif}, T09={t_debasish}"


def test_06_idempotent_replay() -> tuple[bool, str]:
    state, _, _ = _base_state()
    ev = UpdateEvent(
        event_id="e6", day_label="day1", event_type="attendance",
        matched_trainee_id="T03", skill="Computer", status_or_value="A", source_file="att.csv",
    )
    apply_update_event(state, ev)
    apply_update_event(state, ev)
    tp = state.trainees["T03"].track_progress["Computer"]
    passed = tp.sessions_held == 1 and tp.sessions_attended == 0
    return passed, f"Sessions held stayed {tp.sessions_held} after duplicate replay"


def test_07_rule_vendor_skill_mismatch() -> tuple[bool, str]:
    state, vendors, batches = _base_state()
    state.active_plan.tracks[0].vendor_id = "V3"  # BizTalk does not teach Computer
    findings = check_plan_rules(state.active_plan, vendors, batches, state.trainees)
    passed = any("does not teach 'Computer'" in f for f in findings)
    return passed, "Caught BizTalk not teaching Computer"


def test_08_rule_seat_shortage_logic() -> tuple[bool, str]:
    state, vendors, batches = _base_state()
    _, _, _ = agent2_apply_day3_logic_change(state, vendors, batches, payer="ABC", prefer_vendor_id="V2")
    passed = any("12 seats left" in f for f in state.active_plan.rule_findings)
    return passed, "Caught LogicLeap V2 (12 seats) insufficient for 20 trainees"


def test_09_rule_trainee_payer_violation() -> tuple[bool, str]:
    state, vendors, batches = _base_state()
    state.active_plan.tracks[0].payer = "trainee"  # Computer is Rs 4000 > Rs 3000 & no consent
    findings = check_plan_rules(state.active_plan, vendors, batches, state.trainees)
    passed = any("Payer Rule 2" in f for f in findings)
    return passed, "Caught trainee-paid > Rs 3,000 and missing written consent"


def test_10_day3_scope_change_and_60k_approval() -> tuple[bool, str]:
    state, vendors, batches = _base_state()
    state.trainees["T01"].stage = AllowedStage.READY_FOR_INTERVIEW
    plan_v2, impact, _ = agent2_apply_day3_logic_change(state, vendors, batches, payer="ABC", prefer_vendor_id="V4")
    passed = (
        plan_v2.version == 2
        and len(state.plan_history) == 1
        and "T01" in impact["reopened_to_in_training"]
        and state.trainees["T01"].stage == AllowedStage.IN_TRAINING
        and plan_v2.requires_account_lead_approval
    )
    return passed, "Plan v2 created, T01 reopened from Ready for interview, >Rs 60k flagged"


def test_11_stuck_thresholds_and_payer_cost() -> tuple[bool, str]:
    state, _, _ = _base_state()
    # 3 absences for T03 + dropped T02 + 1 cert sitter T01
    for d in range(1, 4):
        apply_update_event(state, UpdateEvent(
            event_id=f"a{d}", day_label=f"day{d}", event_type="attendance",
            matched_trainee_id="T03", skill="Computer", status_or_value="A", source_file=f"d{d}.csv",
        ))
    state.trainees["T02"].stage = AllowedStage.DROPPED
    state.trainees["T01"].track_progress["Computer"] = state.trainees["T01"].track_progress.get(
        "Computer"
    ) or __import__("schemas").TrackProgress(skill="Computer", cert_sat=True, cert_passed=True)
    state.trainees["T01"].track_progress["Computer"].cert_sat = True

    alerts = detect_stuck_and_at_risk(state, "day3")
    costs = calculate_costs_by_payer(state.active_plan, state.trainees)
    # Client pays 4000*20 (non-refundable even if T02 dropped) + 1500*1 cert sitter = 81500
    passed = (
        any(a.trainee_id == "T03" and a.category == "stuck" for a in alerts)
        and costs["client"]["total_inr"] == 81500
        and costs["ABC"]["total_inr"] == 40000
    )
    return passed, f"T03 flagged stuck; Client=Rs {costs['client']['total_inr']:,}, ABC=Rs {costs['ABC']['total_inr']:,}"


def test_12_bad_llm_json_routes_to_review_queue() -> tuple[bool, str]:
    class DummyResp:
        def raise_for_status(self): ...
        def json(self):
            return {"message": {"content": "{not valid json"}}

    with patch("llm_client.requests.post", return_value=DummyResp()):
        parsed, rev = call_local_llm("sys", "usr", ProjectPlan, source_agent="test_agent")
    passed = parsed is None and rev is not None and "retry" in rev.reason.lower()
    return passed, "Malformed LLM JSON retried once and routed to human review queue"


def main() -> None:
    tests = [
        ("01. Normal pass transition", test_01_normal_pass_transition),
        ("02. Uncertain note held (not absent)", test_02_uncertain_note_not_absent),
        ("03. Rumour drop blocked", test_03_rumour_drop_blocked),
        ("04. Written email drop allowed", test_04_written_drop_allowed),
        ("05. Name matching & Riya disambiguation", test_05_name_matching_and_riya_disambiguation),
        ("06. Idempotent replay", test_06_idempotent_replay),
        ("07. Rule: vendor skill mismatch", test_07_rule_vendor_skill_mismatch),
        ("08. Rule: LogicLeap 12-seat shortage", test_08_rule_seat_shortage_logic),
        ("09. Rule: trainee payer >3k / no consent", test_09_rule_trainee_payer_violation),
        ("10. Day 3 scope change & >60k approval", test_10_day3_scope_change_and_60k_approval),
        ("11. Stuck threshold & payer cost math", test_11_stuck_thresholds_and_payer_cost),
        ("12. Bad LLM JSON -> review queue", test_12_bad_llm_json_routes_to_review_queue),
    ]

    score = 0
    print(f"{'TEST CASE':<42} | {'RESULT':<6} | DETAIL")
    print("-" * 105)
    for name, fn in tests:
        ok, detail = fn()
        score += int(ok)
        status = "PASS" if ok else "FAIL"
        print(f"{name:<42} | {status:<6} | {detail}")

    print("-" * 105)
    print(f"OVERALL SCORE: {score}/{len(tests)} ({round(score / len(tests) * 100)}%)")


if __name__ == "__main__":
    main()