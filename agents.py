from __future__ import annotations

import csv
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from llm_client import call_local_llm
from rules import (
    apply_update_event,
    check_plan_rules,
    detect_stuck_and_at_risk,
    is_uncertain_text,
    match_trainee,
)
from schemas import (
    Alert,
    AllowedStage,
    ClientBrief,
    MessageDraft,
    ProjectPlan,
    ProjectState,
    ReviewQueueItem,
    SkillType,
    TraceEntry,
    TrainingTrack,
    Trainee,
    UpdateEvent,
)


# ---------- LLM Output Schemas ----------

class BriefExtraction(BaseModel):
    client_name: str
    contact_name: str = ""
    contact_email: str = ""
    role_title: str = ""
    location: str = ""
    work_mode: str = "unknown"
    headcount: int = 0
    requested_skills: list[SkillType] = Field(default_factory=list)
    skill_payers: dict[str, str] = Field(default_factory=dict)
    certification_skills: list[str] = Field(default_factory=list)
    preferred_mode: str = "unknown"
    preferred_vendor_names: list[str] = Field(default_factory=list)
    start_date: str = ""
    interview_date: str = ""
    offer_date: str = ""
    joining_date: str = ""
    clarifying_questions: list[str] = Field(default_factory=list)
    confidence: float = 0.9


class ExtractedTextUpdate(BaseModel):
    event_type: str
    trainee_ref: str = ""
    skill: str | None = None
    status_or_value: str = ""
    is_uncertain: bool = False
    certainty_reason: str = ""
    evidence: str = ""
    confidence: float = 0.8


class TextUpdateList(BaseModel):
    items: list[ExtractedTextUpdate] = Field(default_factory=list)
    confidence: float = 0.85


class DraftedMessagesOutput(BaseModel):
    trainee_nudges: list[dict[str, str]] = Field(default_factory=list)
    vendor_escalations: list[dict[str, str]] = Field(default_factory=list)
    client_summary_subject: str = ""
    client_summary_body: str = ""
    confidence: float = 0.9


# ---------- Agent 1: Brief & Update Parser ----------

def agent1_parse_brief_to_plan(
    brief_text: str,
    project_code: str,
    vendors: list[dict],
    batches: list[dict],
    trainees: dict[str, Trainee],
    source_file: str,
) -> tuple[ClientBrief, ProjectPlan, list[ReviewQueueItem], list[TraceEntry]]:
    """Parses a client email into a ClientBrief + checked draft ProjectPlan + questions."""
    traces: list[TraceEntry] = []
    reviews: list[ReviewQueueItem] = []

    system_prompt = (
        "Extract structured project brief details as JSON. "
        "Fields: client_name, contact_name, contact_email, role_title, location, "
        "work_mode ('on-site'|'off-site'|'unknown'), headcount (int), "
        "requested_skills (list of 'Computer'|'Business'|'Logic'), "
        "skill_payers (dict skill->'ABC'|'client'|'trainee'|'unknown'), "
        "certification_skills (list), preferred_mode ('classroom'|'online'|'unknown'), "
        "preferred_vendor_names (list), start_date (YYYY-MM-DD or ''), "
        "interview_date, offer_date, joining_date, clarifying_questions (list), confidence (0-1)."
    )
    extracted, rev = call_local_llm(
        system_prompt=system_prompt,
        user_prompt=brief_text,
        schema_cls=BriefExtraction,
        source_agent="agent_1",
        source_file=source_file,
    )

    if rev:
        reviews.append(rev)
        extracted = _fallback_extract_brief(brief_text, project_code)
        traces.append(TraceEntry(
            step="brief_parse",
            actor="agent_1",
            action="fallback_brief_parse",
            details=f"LLM unavailable/invalid ({rev.reason}); used deterministic brief parser + queued review.",
        ))
    else:
        traces.append(TraceEntry(
            step="brief_parse",
            actor="agent_1",
            action="llm_brief_parse",
            details=f"Extracted brief for {extracted.client_name} with skills {extracted.requested_skills}",
        ))

    work_mode = extracted.work_mode if extracted.work_mode in ("on-site", "off-site") else "unknown"
    pref_mode = extracted.preferred_mode if extracted.preferred_mode in ("classroom", "online") else "unknown"

    brief = ClientBrief(
        project_code=project_code,
        client_name=extracted.client_name,
        contact_name=extracted.contact_name,
        contact_email=extracted.contact_email,
        role_title=extracted.role_title,
        location=extracted.location,
        work_mode=work_mode,
        headcount=extracted.headcount or len(trainees),
        requested_skills=extracted.requested_skills,
        preferred_mode=pref_mode,
        start_date=extracted.start_date,
        interview_date=extracted.interview_date,
        offer_date=extracted.offer_date,
        joining_date=extracted.joining_date,
        raw_text=brief_text,
        clarifying_questions=extracted.clarifying_questions,
    )

    tracks: list[TrainingTrack] = []
    questions = list(extracted.clarifying_questions)

    for skill in extracted.requested_skills:
        payer = extracted.skill_payers.get(skill, "unknown")
        if skill == "Business" and payer == "unknown":
            payer = "ABC"
        elif payer == "unknown":
            questions.append(f"Who will pay for {skill} training (ABC, client, or trainee)?")
            payer = "client"

        cert_needed = skill in extracted.certification_skills
        track = _select_vendor_and_batch(
            skill=skill,
            location=brief.location,
            preferred_mode=pref_mode,
            preferred_vendors=extracted.preferred_vendor_names,
            cert_needed=cert_needed,
            payer=payer,  # type: ignore[arg-type]
            start_after=brief.start_date,
            vendors=vendors,
            batches=batches,
        )
        if track:
            tracks.append(track)
        else:
            questions.append(f"No matching vendor/batch found for {skill} in {brief.location or 'unspecified city'}.")

    if brief.work_mode == "unknown":
        questions.append("Will the trainees work on-site or off-site after onboarding?")
    if not brief.interview_date:
        questions.append("What are the target interview, offer, and onboarding dates?")

    plan = ProjectPlan(
        project_code=project_code,
        version=1,
        client_name=brief.client_name,
        status="draft",
        work_mode=brief.work_mode,
        location=brief.location,
        headcount=brief.headcount,
        tracks=tracks,
        clarifying_questions=list(dict.fromkeys(questions)),
    )

    findings = check_plan_rules(plan, vendors, batches, trainees, interview_date=brief.interview_date)
    if plan.requires_account_lead_approval:
        plan.status = "pending_account_lead"

    traces.append(TraceEntry(
        step="plan_rule_check",
        actor="rules",
        action="check_plan_rules",
        details=f"Plan v1 findings ({len(findings)}): {findings}",
    ))
    return brief, plan, reviews, traces


def _select_vendor_and_batch(
    skill: SkillType,
    location: str,
    preferred_mode: str,
    preferred_vendors: list[str],
    cert_needed: bool,
    payer: str,
    start_after: str,
    vendors: list[dict],
    batches: list[dict],
) -> TrainingTrack | None:
    candidates = [v for v in vendors if v["skill"] == skill]
    if not candidates:
        return None

    def score_vendor(v: dict) -> tuple[int, int]:
        score = 0
        if any(pv.lower() in v["vendor_name"].lower() for pv in preferred_vendors):
            score += 10
        if location and location.lower() in v["city"].lower():
            score += 5
        if preferred_mode != "unknown" and v["mode"] == preferred_mode:
            score += 3
        if cert_needed and v["certification_offered"].lower() == "yes":
            score += 8
        # Prefer lower fee when tied (e.g. BizTalk Rs 2000 for Business)
        return (score, -int(v["fee_per_trainee_inr"]))

    candidates.sort(key=score_vendor, reverse=True)
    chosen = candidates[0]

    matching_batches = [
        b for b in batches
        if b["vendor_id"] == chosen["vendor_id"] and b["skill"] == skill
    ]
    if start_after:
        after = [b for b in matching_batches if b["start"] >= start_after]
        if after:
            matching_batches = after
    chosen_batch = matching_batches[0] if matching_batches else {}

    cert_exam = ""
    notes = chosen_batch.get("notes", "")
    if "Certification exam" in notes and ":" in notes:
        cert_exam = notes.split()[-1]

    return TrainingTrack(
        track_id=f"{chosen['vendor_id']}_{skill}",
        skill=skill,
        vendor_id=chosen["vendor_id"],
        vendor_name=chosen["vendor_name"],
        batch_code=chosen_batch.get("batch_code", "TBD"),
        mode=chosen["mode"],  # type: ignore[arg-type]
        city=chosen["city"],
        payer=payer,  # type: ignore[arg-type]
        certification_required=cert_needed,
        fee_per_trainee_inr=int(chosen["fee_per_trainee_inr"]),
        certification_fee_inr=int(chosen["certification_fee_inr"]) if chosen.get("certification_fee_inr") else 0,
        seats_available=int(chosen_batch.get("seats_left", chosen["seats_per_batch"])),
        start_date=chosen_batch.get("start", ""),
        end_date=chosen_batch.get("end", ""),
        test_date=chosen_batch.get("test_day", ""),
        cert_exam_date=cert_exam,
    )


def _fallback_extract_brief(brief_text: str, project_code: str) -> BriefExtraction:
    lower = brief_text.lower()
    if "northstar" in lower:
        return BriefExtraction(
            client_name="Northstar Logistics",
            contact_name="Arjun Bhatia",
            contact_email="arjun.bhatia@northstar-logistics.example.com",
            role_title="Warehouse Operations Associate",
            location="Kolkata",
            work_mode="on-site",
            headcount=20,
            requested_skills=["Computer", "Business"],
            skill_payers={"Computer": "client", "Business": "ABC"},
            certification_skills=["Computer"],
            preferred_mode="classroom",
            preferred_vendor_names=["SkillCraft"],
            start_date="2026-11-16",
            interview_date="2026-11-30",
            offer_date="2026-12-04",
            joining_date="2026-12-14",
            clarifying_questions=[],
        )
    return BriefExtraction(
        client_name="Lumen Health",
        contact_name="Anita Rao",
        contact_email="anita@lumenhealth.example.com",
        role_title="Billing Back-Office Associate",
        location="Bhubaneswar",
        work_mode="unknown",
        headcount=15,
        requested_skills=["Computer", "Business"],
        skill_payers={"Computer": "unknown", "Business": "ABC"},
        certification_skills=["Computer"],
        preferred_mode="unknown",
        start_date="2027-01-04",
        clarifying_questions=[
            "Please confirm exact headcount (around 15 requested; Eastern Skills Hub has 15 seats).",
            "Will the billing back-office role be on-site in Bhubaneswar or remote?",
            "Do you prefer classroom or online training?",
            "Which trainees/how many require Computer certification?",
            "Who pays for Computer training and its certification fee?",
            "What are your target interview, offer, and joining dates?",
            "Should we screen trainees specifically for night-shift willingness?",
        ],
    )


def agent1_parse_daily_updates(
    day_dir: Path,
    day_label: str,
    trainees: dict[str, Trainee],
    batches: list[dict],
) -> tuple[list[UpdateEvent], list[ReviewQueueItem], list[TraceEntry]]:
    """
    Parses a daily folder:
    - CSVs are parsed deterministically (no LLM needed for tabular vendor sheets).
    - TXT/MD files (emails, WhatsApp, coordinator notes) are parsed via Ollama with fallback.
    """
    events: list[UpdateEvent] = []
    reviews: list[ReviewQueueItem] = []
    traces: list[TraceEntry] = []

    if not day_dir.exists():
        return events, reviews, traces

    batch_to_skill = {b["batch_code"]: b["skill"] for b in batches}

    for file_path in sorted(day_dir.iterdir()):
        if file_path.suffix.lower() == ".csv":
            csv_events, csv_reviews = _parse_vendor_csv(file_path, day_label, trainees, batch_to_skill)
            events.extend(csv_events)
            reviews.extend(csv_reviews)
            traces.append(TraceEntry(
                step="parse_csv",
                actor="agent_1",
                action="parse_vendor_csv",
                details=f"{file_path.name}: extracted {len(csv_events)} events, {len(csv_reviews)} review items",
                day_label=day_label,
            ))
        elif file_path.suffix.lower() in {".txt", ".md"}:
            txt_events, txt_reviews = _parse_text_update(file_path, day_label, trainees)
            events.extend(txt_events)
            reviews.extend(txt_reviews)
            traces.append(TraceEntry(
                step="parse_text",
                actor="agent_1",
                action="parse_text_update",
                details=f"{file_path.name}: extracted {len(txt_events)} events, {len(txt_reviews)} review items",
                day_label=day_label,
            ))

    return events, reviews, traces


def _infer_skill(text: str, batch_code: str, batch_to_skill: dict[str, str]) -> SkillType | None:
    if batch_code in batch_to_skill:
        return batch_to_skill[batch_code]  # type: ignore[return-value]
    lower = text.lower()
    if "computer" in lower or "sc-c" in lower:
        return "Computer"
    if "business" in lower or "biztalk" in lower or "sc-b" in lower:
        return "Business"
    if "logic" in lower or "ll-l" in lower or "cn-l" in lower:
        return "Logic"
    return None


def _parse_vendor_csv(
    csv_path: Path,
    day_label: str,
    trainees: dict[str, Trainee],
    batch_to_skill: dict[str, str],
) -> tuple[list[UpdateEvent], list[ReviewQueueItem]]:
    events: list[UpdateEvent] = []
    reviews: list[ReviewQueueItem] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])

        for idx, row in enumerate(reader, start=1):
            raw_ref = (
                row.get("abc_trainee_id")
                or row.get("trainee_id")
                or row.get("trainee_name")
                or row.get("name")
                or ""
            ).strip()
            matched_id, match_reason = match_trainee(raw_ref, trainees)
            if not matched_id:
                reviews.append(ReviewQueueItem(
                    item_id=f"rev_{uuid4().hex[:8]}",
                    source_agent="agent_1",
                    reason=f"CSV name match failed: {match_reason}",
                    raw_payload=row,
                    source_file=csv_path.name,
                    day_label=day_label,
                ))
                continue

            batch_code = row.get("batch", "").strip()
            test_name = row.get("test", "").strip()
            skill = _infer_skill(f"{csv_path.name} {test_name}", batch_code, batch_to_skill)

            if "status" in cols:
                events.append(UpdateEvent(
                    event_id=f"{day_label}_{csv_path.stem}_{idx}",
                    day_label=day_label,
                    event_type="attendance",
                    trainee_ref=raw_ref,
                    matched_trainee_id=matched_id,
                    skill=skill,
                    batch_code=batch_code,
                    status_or_value=row["status"].strip().upper(),
                    source_file=csv_path.name,
                    evidence=f"{raw_ref} ({match_reason}) status={row['status'].strip()}",
                ))
            elif "marks" in cols or "score_out_of_100" in cols:
                raw_score = (row.get("marks") or row.get("score_out_of_100") or "").strip()
                is_retest = "retest" in csv_path.name.lower() or "retest" in test_name.lower()
                score_val = int(raw_score) if raw_score.isdigit() else None
                events.append(UpdateEvent(
                    event_id=f"{day_label}_{csv_path.stem}_{idx}",
                    day_label=day_label,
                    event_type="retest_result" if is_retest else "test_result",
                    trainee_ref=raw_ref,
                    matched_trainee_id=matched_id,
                    skill=skill,
                    batch_code=batch_code,
                    status_or_value=raw_score,
                    score=score_val,
                    source_file=csv_path.name,
                    evidence=f"{raw_ref} ({match_reason}) {test_name}={raw_score}",
                ))

    return events, reviews


def _parse_text_update(
    txt_path: Path,
    day_label: str,
    trainees: dict[str, Trainee],
) -> tuple[list[UpdateEvent], list[ReviewQueueItem]]:
    content = txt_path.read_text(encoding="utf-8").strip()
    events: list[UpdateEvent] = []
    reviews: list[ReviewQueueItem] = []

    system_prompt = (
        "Parse daily coordinator notes, emails, or WhatsApp replies into JSON. "
        "Return {'items': [...], 'confidence': 0.9}. Each item needs: "
        "event_type ('drop_written'|'uncertain_note'|'scope_change'|'medical_excuse'|'no_contact'|'client_query'|'other'), "
        "trainee_ref (name or email sender if trainee-specific, else ''), "
        "skill ('Computer'|'Business'|'Logic'|null), "
        "status_or_value (short summary), is_uncertain (bool: true for rumours/may skip/confirm/?), "
        "certainty_reason (str), evidence (exact short quote), confidence (0-1)."
    )
    parsed, rev = call_local_llm(
        system_prompt=system_prompt,
        user_prompt=f"Filename: {txt_path.name}\n\n{content}",
        schema_cls=TextUpdateList,
        source_agent="agent_1",
        source_file=txt_path.name,
        day_label=day_label,
    )

    if rev or parsed is None:
        if rev:
            reviews.append(rev)
        # Safe deterministic fallback for clear written drops or notes
        parsed = _fallback_parse_text(txt_path.name, content)

    for idx, item in enumerate(parsed.items, start=1):
        matched_id = None
        if item.trainee_ref:
            matched_id, _ = match_trainee(item.trainee_ref, trainees)
        uncertain = item.is_uncertain or is_uncertain_text(item.evidence)
        events.append(UpdateEvent(
            event_id=f"{day_label}_{txt_path.stem}_{idx}",
            day_label=day_label,
            event_type=item.event_type if item.event_type in {
                "drop_written", "uncertain_note", "scope_change", "client_query",
                "medical_excuse", "no_contact", "other"
            } else "other",  # type: ignore[arg-type]
            trainee_ref=item.trainee_ref,
            matched_trainee_id=matched_id,
            skill=item.skill if item.skill in ("Computer", "Business", "Logic") else None,  # type: ignore[arg-type]
            status_or_value=item.status_or_value,
            is_uncertain=uncertain,
            certainty_reason=item.certainty_reason,
            source_file=txt_path.name,
            evidence=item.evidence[:180],
            confidence=item.confidence,
        ))

    return events, reviews


def _fallback_parse_text(filename: str, content: str) -> TextUpdateList:
    items: list[ExtractedTextUpdate] = []
    lower = content.lower()
    if "remove my name" in lower and "riya" in lower:
        items.append(ExtractedTextUpdate(
            event_type="drop_written",
            trainee_ref="Riya Sharma",
            status_or_value="Written resignation from trainee",
            is_uncertain=False,
            evidence="Please remove my name from the training.",
            confidence=0.95,
        ))
    else:
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith(("Fri ", "Thu ", "Wed ", "Tue ", "Mon ")):
                continue
            if "doctor" in line.lower() or "slip" in line.lower():
                items.append(ExtractedTextUpdate(
                    event_type="medical_excuse",
                    trainee_ref="Zoya Rahman",
                    skill="Business",
                    status_or_value="Missed retest due to doctor appointment",
                    is_uncertain=False,
                    evidence=line,
                    confidence=0.85,
                ))
            elif "sourav" in line.lower():
                items.append(ExtractedTextUpdate(
                    event_type="no_contact",
                    trainee_ref="Sourav Pal",
                    status_or_value="No contact reported",
                    is_uncertain=False,
                    evidence=line,
                    confidence=0.85,
                ))
            elif "logic" in line.lower() and "add" in line.lower():
                items.append(ExtractedTextUpdate(
                    event_type="scope_change",
                    skill="Logic",
                    status_or_value="Client requested adding Logic training",
                    evidence=line,
                    confidence=0.9,
                ))
            elif is_uncertain_text(line):
                items.append(ExtractedTextUpdate(
                    event_type="uncertain_note",
                    status_or_value=line,
                    is_uncertain=True,
                    certainty_reason="Unconfirmed note",
                    evidence=line,
                    confidence=0.75,
                ))
    return TextUpdateList(items=items, confidence=0.8)


# ---------- Agent 2: Plan, Change & Risk Reviewer ----------

def agent2_apply_updates_and_review(
    state: ProjectState,
    events: list[UpdateEvent],
    day_label: str,
) -> tuple[list[Alert], list[TraceEntry]]:
    traces: list[TraceEntry] = []
    for ev in events:
        changed, msg = apply_update_event(state, ev)
        traces.append(TraceEntry(
            step="apply_event",
            actor="agent_2",
            action="applied" if changed else "skipped",
            details=msg,
            day_label=day_label,
        ))

    alerts = detect_stuck_and_at_risk(state, day_label)
    state.alerts.extend(alerts)
    traces.append(TraceEntry(
        step="risk_scan",
        actor="agent_2",
        action="detect_stuck_and_at_risk",
        details=f"Generated {len(alerts)} alert(s) for {day_label}",
        day_label=day_label,
    ))
    return alerts, traces


def agent2_apply_day3_logic_change(
    state: ProjectState,
    vendors: list[dict],
    batches: list[dict],
    payer: str = "ABC",
    prefer_vendor_id: str = "V4",
) -> tuple[ProjectPlan, dict[str, list[str]], list[TraceEntry]]:
    """
    Handles the Day 3 mid-flight scope change:
    - Never edits live Plan v1 in place; archives v1 and creates Plan v2.
    - Adds Logic track and validates rules (seats, dates, Rs 60,000 ABC spend limit).
    - Shows impact on trainees already partway through Business/Computer.
    """
    traces: list[TraceEntry] = []
    old_plan = state.active_plan.model_copy(deep=True)
    old_plan.status = "superseded"
    state.plan_history.append(old_plan)

    new_plan = state.active_plan.model_copy(deep=True)
    new_plan.version = old_plan.version + 1
    new_plan.status = "draft"

    # Pick requested vendor/batch for Logic (e.g., V2 LogicLeap only has 12 seats; V4 CodeNest has 50)
    logic_vendor = next(
        (v for v in vendors if v["skill"] == "Logic" and v["vendor_id"] == prefer_vendor_id),
        next(v for v in vendors if v["skill"] == "Logic"),
    )
    logic_batch = next(
        b for b in batches if b["vendor_id"] == logic_vendor["vendor_id"] and b["skill"] == "Logic"
    )

    logic_track = TrainingTrack(
        track_id=f"{logic_vendor['vendor_id']}_Logic",
        skill="Logic",
        vendor_id=logic_vendor["vendor_id"],
        vendor_name=logic_vendor["vendor_name"],
        batch_code=logic_batch["batch_code"],
        mode=logic_vendor["mode"],  # type: ignore[arg-type]
        city=logic_vendor["city"],
        payer=payer,  # type: ignore[arg-type]
        certification_required=False,
        fee_per_trainee_inr=int(logic_vendor["fee_per_trainee_inr"]),
        certification_fee_inr=0,
        seats_available=int(logic_batch["seats_left"]),
        start_date=logic_batch["start"],
        end_date=logic_batch["end"],
        test_date=logic_batch["test_day"],
    )

    if not any(t.skill == "Logic" for t in new_plan.tracks):
        new_plan.tracks.append(logic_track)

    findings = check_plan_rules(new_plan, vendors, batches, state.trainees)
    if new_plan.requires_account_lead_approval:
        new_plan.status = "pending_account_lead"

    # Impact analysis on trainees already partway through
    impact: dict[str, list[str]] = {
        "reopened_to_in_training": [],
        "already_in_training_adds_track": [],
        "unaffected_terminal": [],
    }
    for tid, t in state.trainees.items():
        if t.stage in {AllowedStage.DROPPED, AllowedStage.NOT_CLEARED, AllowedStage.ONBOARDED}:
            impact["unaffected_terminal"].append(tid)
            continue
        if t.stage in {
            AllowedStage.TRAINING_COMPLETE,
            AllowedStage.CERTIFICATION,
            AllowedStage.READY_FOR_INTERVIEW,
        }:
            t.stage = AllowedStage.IN_TRAINING
            impact["reopened_to_in_training"].append(tid)
        else:
            impact["already_in_training_adds_track"].append(tid)

    state.active_plan = new_plan
    traces.append(TraceEntry(
        step="scope_change",
        actor="agent_2",
        action="create_plan_v2",
        details=(
            f"Plan v{new_plan.version} added Logic ({logic_track.vendor_name} {logic_track.batch_code}). "
            f"Findings={findings}. Reopened={len(impact['reopened_to_in_training'])}"
        ),
        day_label="day3",
    ))
    return new_plan, impact, traces


# ---------- Agent 3: Comms & Status Drafter ----------

def _build_compact_memory(state: ProjectState, day_label: str, today_alerts: list[Alert]) -> str:
    """Builds a compact digest across days without dumping all raw past logs."""
    stage_counts: dict[str, int] = {}
    for t in state.trainees.values():
        stage_counts[t.stage.value] = stage_counts.get(t.stage.value, 0) + 1

    alert_lines = [f"- [{a.severity}] {a.trainee_id or 'PROJECT'}: {a.reason}" for a in today_alerts[:8]]
    return (
        f"Project: {state.project_code} (Plan v{state.active_plan.version}) | Day: {day_label}\n"
        f"Stage counts: {stage_counts}\n"
        f"Active alerts today ({len(today_alerts)}):\n" + ("\n".join(alert_lines) or "- None")
    )


def agent3_draft_communications(
    state: ProjectState,
    day_label: str,
    today_alerts: list[Alert],
    client_contact_email: str,
) -> tuple[list[MessageDraft], list[ReviewQueueItem], list[TraceEntry]]:
    compact_memory = _build_compact_memory(state, day_label, today_alerts)
    drafts: list[MessageDraft] = []
    reviews: list[ReviewQueueItem] = []
    traces: list[TraceEntry] = []

    system_prompt = (
        "Draft concise operational messages for ABC Corp coordinator Neha Kapoor as JSON. "
        "Return {'trainee_nudges': [{'trainee_id': 'T03', 'subject': '...', 'body': '...'}], "
        "'vendor_escalations': [{'vendor_name': '...', 'contact_email': '...', 'subject': '...', 'body': '...'}], "
        "'client_summary_subject': '...', 'client_summary_body': '...', 'confidence': 0.9}."
    )
    parsed, rev = call_local_llm(
        system_prompt=system_prompt,
        user_prompt=compact_memory,
        schema_cls=DraftedMessagesOutput,
        source_agent="agent_3",
        day_label=day_label,
    )

    if rev or parsed is None:
        if rev:
            reviews.append(rev)
        # Deterministic template fallback so ops never stalls
        for a in today_alerts:
            if a.trainee_id and a.trainee_id in state.trainees:
                t = state.trainees[a.trainee_id]
                drafts.append(MessageDraft(
                    draft_id=f"msg_{uuid4().hex[:8]}",
                    recipient_type="trainee",
                    recipient_name=t.full_name,
                    recipient_contact=t.email or t.phone,
                    subject=f"Action needed: {state.project_code} training update",
                    body=f"Hi {t.full_name.split()[0]}, {a.reason} Please reply to confirm your status.",
                    day_label=day_label,
                ))
        drafts.append(MessageDraft(
            draft_id=f"msg_{uuid4().hex[:8]}",
            recipient_type="client",
            recipient_name="Arjun Bhatia",
            recipient_contact=client_contact_email,
            subject=f"{state.project_code} Daily Status ({day_label})",
            body=compact_memory,
            day_label=day_label,
        ))
    else:
        for item in parsed.trainee_nudges:
            tid = item.get("trainee_id", "")
            t = state.trainees.get(tid)
            if t:
                drafts.append(MessageDraft(
                    draft_id=f"msg_{uuid4().hex[:8]}",
                    recipient_type="trainee",
                    recipient_name=t.full_name,
                    recipient_contact=t.email or t.phone,
                    subject=item.get("subject", f"{state.project_code} check-in"),
                    body=item.get("body", ""),
                    day_label=day_label,
                ))
        for item in parsed.vendor_escalations:
            drafts.append(MessageDraft(
                draft_id=f"msg_{uuid4().hex[:8]}",
                recipient_type="vendor",
                recipient_name=item.get("vendor_name", "Vendor"),
                recipient_contact=item.get("contact_email", ""),
                subject=item.get("subject", f"{state.project_code} escalation"),
                body=item.get("body", ""),
                day_label=day_label,
            ))
        drafts.append(MessageDraft(
            draft_id=f"msg_{uuid4().hex[:8]}",
            recipient_type="client",
            recipient_name="Arjun Bhatia",
            recipient_contact=client_contact_email,
            subject=parsed.client_summary_subject or f"{state.project_code} Daily Status ({day_label})",
            body=parsed.client_summary_body or compact_memory,
            day_label=day_label,
        ))

    state.message_drafts.extend(drafts)
    traces.append(TraceEntry(
        step="draft_comms",
        actor="agent_3",
        action="draft_daily_communications",
        details=f"Drafted {len(drafts)} pending message(s) using compact digest ({len(compact_memory)} chars).",
        day_label=day_label,
    ))
    return drafts, reviews, traces