from __future__ import annotations

import csv
import difflib
import hashlib
import re
from pathlib import Path

from schemas import (
    Alert,
    AllowedStage,
    ProjectPlan,
    ProjectState,
    SkillType,
    TrackProgress,
    Trainee,
    UncertainFlag,
    UpdateEvent,
)

# Hard thresholds from reference/how_we_run_projects.md & payer_rules.md
ATTENDANCE_THRESHOLD_PCT = 80.0
PASS_MARK = 60
MAX_TRAINEE_PAY_INR = 3000
ABC_LEAD_APPROVAL_LIMIT_INR = 60000
STUCK_ABSENCE_THRESHOLD = 3
NO_CONTACT_AT_RISK_DAYS = 2
NO_CONTACT_DROP_DAYS = 3
MIN_NUDGES_FOR_DROP = 2

UNCERTAIN_KEYWORDS = (
    "may skip",
    "might skip",
    "confirm",
    "rumour",
    "rumor",
    "heard",
    "not sure",
    "maybe",
    "probably",
    "?",
)

# Allowed stage transitions (state machine)
ALLOWED_TRANSITIONS: dict[AllowedStage, set[AllowedStage]] = {
    AllowedStage.ENROLLED: {
        AllowedStage.IN_TRAINING,
        AllowedStage.DROPPED,
    },
    AllowedStage.IN_TRAINING: {
        AllowedStage.TRAINING_COMPLETE,
        AllowedStage.NOT_CLEARED,
        AllowedStage.DROPPED,
    },
    AllowedStage.TRAINING_COMPLETE: {
        AllowedStage.IN_TRAINING,  # Allowed if a mid-flight scope change adds a new track
        AllowedStage.CERTIFICATION,
        AllowedStage.READY_FOR_INTERVIEW,
        AllowedStage.DROPPED,
    },
    AllowedStage.CERTIFICATION: {
        AllowedStage.IN_TRAINING,  # Allowed if a mid-flight scope change adds a new track
        AllowedStage.READY_FOR_INTERVIEW,
        AllowedStage.NOT_CLEARED,
        AllowedStage.DROPPED,
    },
    AllowedStage.READY_FOR_INTERVIEW: {
        AllowedStage.IN_TRAINING,  # Allowed if a mid-flight scope change adds a new track
        AllowedStage.INTERVIEWED,
        AllowedStage.DROPPED,
    },
    AllowedStage.INTERVIEWED: {
        AllowedStage.SHORTLISTED,
        AllowedStage.NOT_CLEARED,
        AllowedStage.DROPPED,
    },
    AllowedStage.SHORTLISTED: {
        AllowedStage.OFFERED,
        AllowedStage.DROPPED,
    },
    AllowedStage.OFFERED: {
        AllowedStage.ONBOARDED,
        AllowedStage.DROPPED,
    },
    AllowedStage.ONBOARDED: set(),
    AllowedStage.DROPPED: set(),
    AllowedStage.NOT_CLEARED: set(),
}


def load_vendors(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_vendor_batches(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_roster(csv_path: Path) -> dict[str, Trainee]:
    trainees: dict[str, Trainee] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            tid = row["trainee_id"].strip()
            trainees[tid] = Trainee(
                trainee_id=tid,
                full_name=row["full_name"].strip(),
                phone=row.get("phone", "").strip(),
                email=row.get("email", "").strip(),
                city=row.get("city", "").strip(),
                sourced_from=row.get("sourced_from", "").strip(),
            )
    return trainees


def _normalize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z\s]", " ", name.lower())
    replacements = {
        "mohd": "mohammed",
        "debashis": "debasish",
        "mondal": "mandal",
    }
    tokens = [replacements.get(tok, tok) for tok in cleaned.split()]
    return " ".join(tokens)


def match_trainee(
    raw_ref: str,
    trainees: dict[str, Trainee],
) -> tuple[str | None, str]:
    """Deterministically matches a vendor trainee ID or messy name to the roster."""
    ref = raw_ref.strip()
    if not ref:
        return None, "Empty trainee reference"

    # 1. Direct ID match (e.g. BizTalk uses abc_trainee_id like T05)
    if ref.upper() in trainees:
        return ref.upper(), "Exact trainee_id match"

    # 2. Exact full name match (protects Riya Sharma vs Riya Sarma)
    for tid, t in trainees.items():
        if t.full_name.lower() == ref.lower():
            return tid, "Exact name match"

    norm_ref = _normalize_name(ref)
    ref_tokens = norm_ref.split()

    # 3. Initial / prefix match (e.g. "Kavya I." -> "Kavya Iyer", "Lakshmi N" -> "Lakshmi Nair")
    if len(ref_tokens) >= 2 and len(ref_tokens[-1]) == 1:
        first = ref_tokens[0]
        last_initial = ref_tokens[-1]
        candidates = []
        for tid, t in trainees.items():
            t_tokens = _normalize_name(t.full_name).split()
            if len(t_tokens) >= 2 and t_tokens[0] == first and t_tokens[-1].startswith(last_initial):
                candidates.append(tid)
        if len(candidates) == 1:
            return candidates[0], f"First-name + last-initial match ({ref})"

    # 4. Normalized fuzzy match with strict ambiguity guard
    scored: list[tuple[float, str]] = []
    for tid, t in trainees.items():
        score = difflib.SequenceMatcher(None, norm_ref, _normalize_name(t.full_name)).ratio()
        scored.append((score, tid))
    scored.sort(reverse=True)

    if scored and scored[0][0] >= 0.84:
        # Guard against close pairs like Riya Sharma vs Riya Sarma
        if len(scored) > 1 and (scored[0][0] - scored[1][0]) < 0.06 and scored[1][0] >= 0.80:
            return None, f"Ambiguous name '{ref}' (close matches: {scored[0][1]}, {scored[1][1]})"
        return scored[0][1], f"Fuzzy name match ({scored[0][0]:.2f})"

    # 5. Unique first-name match (only when unambiguous, e.g. "Sourav", "Zoya", "Rahul")
    if len(ref_tokens) == 1:
        first_matches = [
            tid for tid, t in trainees.items()
            if _normalize_name(t.full_name).split()[0] == ref_tokens[0]
        ]
        if len(first_matches) == 1:
            return first_matches[0], f"Unique first-name match ({ref})"
        if len(first_matches) > 1:
            return None, f"Ambiguous first name '{ref}' matches {first_matches}"

    return None, f"No confident match for '{ref}'"


def check_plan_rules(
    plan: ProjectPlan,
    vendors: list[dict],
    batches: list[dict],
    trainees: dict[str, Trainee],
    interview_date: str = "",
) -> list[str]:
    """Deterministic validation of vendor skills, seats, payers, and dead ends."""
    findings: list[str] = []
    active_count = sum(
        1 for t in trainees.values() if t.stage not in {AllowedStage.DROPPED, AllowedStage.NOT_CLEARED}
    )
    if active_count == 0:
        active_count = plan.headcount

    abc_committed_spend = 0

    for track in plan.tracks:
        vendor_rows = [
            v for v in vendors
            if v["vendor_id"] == track.vendor_id and v["skill"] == track.skill
        ]
        if not vendor_rows:
            findings.append(
                f"VIOLATION [Skill]: Vendor {track.vendor_id} ({track.vendor_name}) does not teach '{track.skill}'."
            )
            continue

        v_row = vendor_rows[0]
        fee = int(v_row["fee_per_trainee_inr"])
        cert_offered = v_row["certification_offered"].strip().lower() == "yes"
        cert_fee = int(v_row["certification_fee_inr"]) if v_row.get("certification_fee_inr") else 0

        if track.certification_required and not cert_offered:
            findings.append(
                f"VIOLATION [Certification]: {track.vendor_name} does not offer certification for {track.skill}."
            )

        batch_rows = [
            b for b in batches
            if b["vendor_id"] == track.vendor_id and b["batch_code"] == track.batch_code
        ]
        seats_left = int(batch_rows[0]["seats_left"]) if batch_rows else track.seats_available
        batch_end = batch_rows[0]["end"] if batch_rows else track.end_date

        if seats_left < active_count:
            findings.append(
                f"VIOLATION [Seats]: {track.vendor_name} batch {track.batch_code} has {seats_left} seats left, "
                f"but {active_count} active trainees need {track.skill}."
            )

        # Dead-end check: training/cert running past scheduled interview date
        effective_end = track.cert_exam_date or batch_end
        if interview_date and effective_end and effective_end > interview_date:
            findings.append(
                f"DEAD-END [Schedule]: {track.skill} ({track.batch_code}) finishes/exams on {effective_end}, "
                f"after target interview date {interview_date}."
            )

        # Dead-end check: classroom vendor in wrong city
        if track.mode == "classroom" and plan.location:
            if v_row["city"].lower() not in plan.location.lower() and plan.location.lower() not in v_row["city"].lower():
                findings.append(
                    f"DEAD-END [Location]: Classroom vendor {track.vendor_name} is in {v_row['city']}, "
                    f"not {plan.location}."
                )

        # Payer rules
        if track.payer not in ("ABC", "client", "trainee"):
            findings.append(f"VIOLATION [Payer]: Invalid payer '{track.payer}' for {track.skill}.")
        if track.skill == "Business" and track.payer != "ABC":
            findings.append(
                f"WARNING [Payer Rule 3]: ABC pays for Business unless contract explicitly overrides (got {track.payer})."
            )
        if track.payer == "trainee":
            if fee > MAX_TRAINEE_PAY_INR:
                findings.append(
                    f"VIOLATION [Payer Rule 2]: Trainee cannot pay Rs {fee} (> Rs {MAX_TRAINEE_PAY_INR}) for {track.skill}."
                )
            unconsented = [
                t.trainee_id for t in trainees.values()
                if t.stage not in {AllowedStage.DROPPED, AllowedStage.NOT_CLEARED} and not t.trainee_paid_consent
            ]
            if unconsented:
                findings.append(
                    f"VIOLATION [Payer Rule 2]: Trainee-paid {track.skill} lacks written consent from {len(unconsented)} trainee(s)."
                )

        if track.payer == "ABC":
            abc_committed_spend += fee * active_count
            if track.certification_required:
                abc_committed_spend += cert_fee * active_count

    if abc_committed_spend > ABC_LEAD_APPROVAL_LIMIT_INR:
        plan.requires_account_lead_approval = True
        findings.append(
            f"APPROVAL REQUIRED [Payer Rule 5]: ABC spend reaches Rs {abc_committed_spend:,} "
            f"(> Rs {ABC_LEAD_APPROVAL_LIMIT_INR:,}). Account lead approval required before go-live."
        )
    else:
        plan.requires_account_lead_approval = False

    plan.rule_findings = findings
    return findings


def can_transition(current: AllowedStage, target: AllowedStage) -> bool:
    if current == target:
        return True
    return target in ALLOWED_TRANSITIONS.get(current, set())


def transition_trainee_stage(
    trainee: Trainee,
    target: AllowedStage,
    confirmed_drop: bool = False,
) -> tuple[bool, str]:
    if trainee.stage == target:
        return True, f"{trainee.trainee_id} already in {target.value}"

    if target == AllowedStage.DROPPED and not (confirmed_drop or trainee.drop_confirmed):
        return False, f"Blocked unconfirmed drop for {trainee.trainee_id}"

    if not can_transition(trainee.stage, target):
        return False, f"Disallowed transition {trainee.stage.value} -> {target.value} for {trainee.trainee_id}"

    old = trainee.stage.value
    trainee.stage = target
    return True, f"{trainee.trainee_id}: {old} -> {target.value}"


def compute_event_hash(event: UpdateEvent) -> str:
    payload = "|".join([
        event.day_label,
        event.event_type,
        event.matched_trainee_id or event.trainee_ref,
        event.skill or "",
        event.batch_code,
        event.status_or_value,
        str(event.score if event.score is not None else ""),
        event.source_file,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def is_uncertain_text(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in UNCERTAIN_KEYWORDS)


def _ensure_track_progress(trainee: Trainee, skill: SkillType) -> TrackProgress:
    if skill not in trainee.track_progress:
        trainee.track_progress[skill] = TrackProgress(skill=skill)
    return trainee.track_progress[skill]


def _all_required_tracks_done(trainee: Trainee, plan: ProjectPlan) -> tuple[bool, bool]:
    """Returns (all_tests_passed, all_certs_passed)."""
    all_tests = True
    all_certs = True
    for track in plan.tracks:
        tp = trainee.track_progress.get(track.skill)
        if not tp or not tp.test_passed:
            all_tests = False
        if track.certification_required and (not tp or not tp.cert_passed):
            all_certs = False
    return all_tests, all_certs


def apply_update_event(state: ProjectState, event: UpdateEvent) -> tuple[bool, str]:
    """Applies one UpdateEvent idempotently, preserving uncertainty and enforcing stage rules."""
    ev_hash = compute_event_hash(event)
    if ev_hash in state.processed_event_hashes:
        return False, f"Skipped duplicate event {event.event_id} ({ev_hash})"

    tid = event.matched_trainee_id
    if not tid and event.trainee_ref:
        tid, match_msg = match_trainee(event.trainee_ref, state.trainees)
        event.matched_trainee_id = tid
        if not tid:
            state.processed_event_hashes.add(ev_hash)
            return False, f"Unmatched trainee ref '{event.trainee_ref}': {match_msg}"

    if not tid or tid not in state.trainees:
        state.processed_event_hashes.add(ev_hash)
        return False, f"No trainee target for event {event.event_id}"

    trainee = state.trainees[tid]
    trainee.last_update_day = event.day_label

    # Terminal stages are immutable
    if trainee.stage in {AllowedStage.DROPPED, AllowedStage.NOT_CLEARED, AllowedStage.ONBOARDED}:
        state.processed_event_hashes.add(ev_hash)
        return False, f"{tid} is already in terminal stage {trainee.stage.value}"

    # Rule: Never turn uncertain updates/rumours into absences or drops
    if event.is_uncertain or event.event_type == "uncertain_note" or is_uncertain_text(event.evidence):
        trainee.uncertain_flags.append(
            UncertainFlag(
                flag_id=f"flag_{ev_hash}",
                description=event.certainty_reason or event.evidence or event.status_or_value,
                source_file=event.source_file,
                evidence=event.evidence,
                created_day=event.day_label,
            )
        )
        state.processed_event_hashes.add(ev_hash)
        return True, f"{tid}: recorded uncertain flag ('{event.evidence[:60]}'), stage unchanged ({trainee.stage.value})"

    if event.event_type == "drop_written":
        # Written request from trainee satisfies drop rule (a); coordinator confirmation finalizes it
        trainee.drop_confirmed = True
        ok, msg = transition_trainee_stage(trainee, AllowedStage.DROPPED, confirmed_drop=True)
        state.processed_event_hashes.add(ev_hash)
        return ok, msg

    if event.event_type == "no_contact":
        trainee.no_contact_working_days += 1
        state.processed_event_hashes.add(ev_hash)
        return True, f"{tid}: no_contact_working_days={trainee.no_contact_working_days}"

    if event.event_type == "medical_excuse":
        if event.skill:
            tp = _ensure_track_progress(trainee, event.skill)
            tp.test_missed_valid_reason = True
        trainee.uncertain_flags.append(
            UncertainFlag(
                flag_id=f"med_{ev_hash}",
                description=f"Medical excuse reported ({event.skill or 'general'}): verify retest eligibility",
                source_file=event.source_file,
                evidence=event.evidence,
                created_day=event.day_label,
            )
        )
        state.processed_event_hashes.add(ev_hash)
        return True, f"{tid}: logged medical excuse for human review"

    if event.event_type == "attendance" and event.skill:
        tp = _ensure_track_progress(trainee, event.skill)
        tp.sessions_held += 1
        if event.status_or_value.upper() == "P":
            tp.sessions_attended += 1
            trainee.no_contact_working_days = 0
        if trainee.stage == AllowedStage.ENROLLED:
            transition_trainee_stage(trainee, AllowedStage.IN_TRAINING)
        state.processed_event_hashes.add(ev_hash)
        return True, f"{tid} {event.skill} attendance={event.status_or_value} ({tp.sessions_attended}/{tp.sessions_held})"

    if event.event_type == "test_result" and event.skill:
        tp = _ensure_track_progress(trainee, event.skill)
        if trainee.stage == AllowedStage.ENROLLED:
            transition_trainee_stage(trainee, AllowedStage.IN_TRAINING)
        if event.status_or_value.upper() in {"ABSENT", "AB"}:
            tp.test_score = None
            tp.test_passed = False
        elif event.score is not None:
            tp.test_score = event.score
            tp.test_passed = event.score >= PASS_MARK
            if tp.test_passed:
                tp.track_completed = True
        state.processed_event_hashes.add(ev_hash)
        _refresh_trainee_completion_stage(trainee, state.active_plan)
        return True, f"{tid} {event.skill} test={event.score or event.status_or_value} (passed={tp.test_passed})"

    if event.event_type == "retest_result" and event.skill:
        tp = _ensure_track_progress(trainee, event.skill)
        tp.retest_used = True
        if event.status_or_value.upper() in {"ABSENT", "AB"}:
            tp.retest_score = None
            tp.test_passed = False
        elif event.score is not None:
            tp.retest_score = event.score
            tp.test_passed = event.score >= PASS_MARK
            if tp.test_passed:
                tp.track_completed = True
            else:
                # Rule: second retest not allowed -> Not cleared
                transition_trainee_stage(trainee, AllowedStage.NOT_CLEARED)
        state.processed_event_hashes.add(ev_hash)
        _refresh_trainee_completion_stage(trainee, state.active_plan)
        return True, f"{tid} {event.skill} retest={event.score or event.status_or_value} (passed={tp.test_passed})"

    if event.event_type == "cert_result" and event.skill:
        tp = _ensure_track_progress(trainee, event.skill)
        tp.cert_sat = True
        tp.cert_passed = (event.score is not None and event.score >= PASS_MARK) or (
            event.status_or_value.lower() in {"pass", "passed", "certified"}
        )
        state.processed_event_hashes.add(ev_hash)
        _refresh_trainee_completion_stage(trainee, state.active_plan)
        return True, f"{tid} {event.skill} cert_passed={tp.cert_passed}"

    state.processed_event_hashes.add(ev_hash)
    return True, f"{tid}: logged {event.event_type}"


def _refresh_trainee_completion_stage(trainee: Trainee, plan: ProjectPlan) -> None:
    if trainee.stage in {AllowedStage.DROPPED, AllowedStage.NOT_CLEARED, AllowedStage.ONBOARDED}:
        return
    all_tests, all_certs = _all_required_tracks_done(trainee, plan)
    any_cert_needed = any(t.certification_required for t in plan.tracks)

    if all_tests and all_certs:
        if can_transition(trainee.stage, AllowedStage.READY_FOR_INTERVIEW):
            trainee.stage = AllowedStage.READY_FOR_INTERVIEW
    elif all_tests and any_cert_needed:
        if can_transition(trainee.stage, AllowedStage.CERTIFICATION):
            trainee.stage = AllowedStage.CERTIFICATION
    elif all_tests:
        if can_transition(trainee.stage, AllowedStage.TRAINING_COMPLETE):
            trainee.stage = AllowedStage.TRAINING_COMPLETE


def detect_stuck_and_at_risk(state: ProjectState, day_label: str) -> list[Alert]:
    """Deterministic risk detection using explicit thresholds."""
    alerts: list[Alert] = []
    for tid, t in state.trainees.items():
        if t.stage in {AllowedStage.DROPPED, AllowedStage.NOT_CLEARED, AllowedStage.ONBOARDED}:
            continue

        # 1. Absences across tracks (threshold >= 3 or attendance < 80%)
        total_absences = sum(
            max(0, tp.sessions_held - tp.sessions_attended) for tp in t.track_progress.values()
        )
        low_att_skills = [
            f"{sk} ({tp.attendance_pct}%)"
            for sk, tp in t.track_progress.items()
            if tp.sessions_held >= 2 and tp.attendance_pct < ATTENDANCE_THRESHOLD_PCT
        ]
        if total_absences >= STUCK_ABSENCE_THRESHOLD or low_att_skills:
            alerts.append(
                Alert(
                    alert_id=f"alert_att_{day_label}_{tid}",
                    severity="high" if total_absences >= STUCK_ABSENCE_THRESHOLD else "medium",
                    category="stuck" if total_absences >= STUCK_ABSENCE_THRESHOLD else "at_risk",
                    trainee_id=tid,
                    reason=(
                        f"{t.full_name} has {total_absences} absence(s) / low attendance "
                        f"({', '.join(low_att_skills) or 'below 80% rule'})."
                    ),
                    recommended_action="Send attendance nudge and confirm continuation.",
                    day_label=day_label,
                )
            )

        # 2. Test failures & retest states
        for sk, tp in t.track_progress.items():
            if tp.test_score is not None and tp.test_score < PASS_MARK and not tp.retest_used:
                alerts.append(
                    Alert(
                        alert_id=f"alert_retest_{day_label}_{tid}_{sk}",
                        severity="medium",
                        category="at_risk",
                        trainee_id=tid,
                        reason=f"{t.full_name} scored {tp.test_score}/100 in {sk} (< {PASS_MARK}); needs free retest within 7 days.",
                        recommended_action=f"Schedule free {sk} retest and notify trainee & vendor.",
                        day_label=day_label,
                    )
                )
            elif tp.retest_used and not tp.test_passed:
                alerts.append(
                    Alert(
                        alert_id=f"alert_retfail_{day_label}_{tid}_{sk}",
                        severity="high",
                        category="stuck",
                        trainee_id=tid,
                        reason=f"{t.full_name} missed or failed {sk} retest (no second retest allowed under Rule 7).",
                        recommended_action="Coordinator review: confirm Not cleared or verify medical exception.",
                        day_label=day_label,
                    )
                )
            elif tp.test_score is None and not tp.test_passed and t.stage == AllowedStage.IN_TRAINING:
                # Missed initial test (e.g., ABSENT on test day)
                if any(
                    flag.created_day == day_label or not flag.resolved
                    for flag in t.uncertain_flags
                ) or total_absences > 0:
                    pass

        # 3. No contact thresholds
        if t.no_contact_working_days >= NO_CONTACT_DROP_DAYS and t.nudges_sent >= MIN_NUDGES_FOR_DROP:
            alerts.append(
                Alert(
                    alert_id=f"alert_nocontact_{day_label}_{tid}",
                    severity="high",
                    category="stuck",
                    trainee_id=tid,
                    reason=f"{t.full_name} unreachable for {t.no_contact_working_days} working days after {t.nudges_sent} nudges.",
                    recommended_action="Ask coordinator to confirm Drop status.",
                    day_label=day_label,
                )
            )
        elif t.no_contact_working_days >= NO_CONTACT_AT_RISK_DAYS:
            alerts.append(
                Alert(
                    alert_id=f"alert_quiet_{day_label}_{tid}",
                    severity="medium",
                    category="at_risk",
                    trainee_id=tid,
                    reason=f"{t.full_name} has gone quiet ({t.no_contact_working_days} working days without contact).",
                    recommended_action="Send check-in nudge.",
                    day_label=day_label,
                )
            )

        # 4. Unresolved uncertain flags
        unresolved = [f for f in t.uncertain_flags if not f.resolved]
        if unresolved:
            alerts.append(
                Alert(
                    alert_id=f"alert_uncertain_{day_label}_{tid}",
                    severity="medium",
                    category="human_review",
                    trainee_id=tid,
                    reason=f"{t.full_name} has {len(unresolved)} unconfirmed note(s): {unresolved[-1].description}",
                    recommended_action="Coordinator to confirm before changing trainee stage.",
                    day_label=day_label,
                )
            )

    return alerts


def calculate_costs_by_payer(
    plan: ProjectPlan,
    trainees: dict[str, Trainee],
) -> dict[str, dict]:
    """
    Money clarity (Payer Rules 4 & 6):
    - Tuition is charged at enrolment for all enrolled trainees (non-refundable if dropped).
    - Certification is charged ONLY for trainees who sat the certification exam.
    """
    summary: dict[str, dict] = {
        "ABC": {"tuition_inr": 0, "certification_inr": 0, "total_inr": 0, "breakdown": []},
        "client": {"tuition_inr": 0, "certification_inr": 0, "total_inr": 0, "breakdown": []},
        "trainee": {"tuition_inr": 0, "certification_inr": 0, "total_inr": 0, "breakdown": []},
    }
    enrolled_count = len(trainees) if trainees else plan.headcount

    for track in plan.tracks:
        tuition_total = track.fee_per_trainee_inr * enrolled_count
        cert_sitters = sum(
            1 for t in trainees.values()
            if track.skill in t.track_progress and t.track_progress[track.skill].cert_sat
        )
        cert_total = (track.certification_fee_inr * cert_sitters) if track.certification_required else 0

        bucket = summary[track.payer]
        bucket["tuition_inr"] += tuition_total
        bucket["certification_inr"] += cert_total
        bucket["total_inr"] += tuition_total + cert_total
        bucket["breakdown"].append({
            "skill": track.skill,
            "vendor": track.vendor_name,
            "enrolled_charged": enrolled_count,
            "tuition_inr": tuition_total,
            "cert_sat": cert_sitters,
            "certification_inr": cert_total,
        })

    return summary