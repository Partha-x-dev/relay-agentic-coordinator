from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


SkillType = Literal["Computer", "Business", "Logic"]
PayerType = Literal["ABC", "client", "trainee"]


class AllowedStage(str, Enum):
    ENROLLED = "Enrolled"
    IN_TRAINING = "In training"
    TRAINING_COMPLETE = "Training complete"
    CERTIFICATION = "Certification"
    READY_FOR_INTERVIEW = "Ready for interview"
    INTERVIEWED = "Interviewed"
    SHORTLISTED = "Shortlisted"
    OFFERED = "Offered"
    ONBOARDED = "Onboarded"
    DROPPED = "Dropped"
    NOT_CLEARED = "Not cleared"


class ClientBrief(BaseModel):
    project_code: str
    client_name: str
    contact_name: str
    contact_email: str
    role_title: str = ""
    location: str = ""
    work_mode: Literal["on-site", "off-site", "unknown"] = "unknown"
    headcount: int = 0
    requested_skills: list[SkillType] = Field(default_factory=list)
    preferred_mode: Literal["classroom", "online", "unknown"] = "unknown"
    preferred_vendors: dict[str, str] = Field(default_factory=dict)
    start_date: str = ""
    interview_date: str = ""
    offer_date: str = ""
    joining_date: str = ""
    raw_text: str = ""
    clarifying_questions: list[str] = Field(default_factory=list)


class TrainingTrack(BaseModel):
    track_id: str
    skill: SkillType
    vendor_id: str
    vendor_name: str
    batch_code: str
    mode: Literal["classroom", "online"]
    city: str
    payer: PayerType
    certification_required: bool = False
    fee_per_trainee_inr: int = 0
    certification_fee_inr: int = 0
    seats_available: int = 0
    start_date: str = ""
    end_date: str = ""
    test_date: str = ""
    cert_exam_date: str = ""


class ProjectPlan(BaseModel):
    project_code: str
    version: int = 1
    client_name: str
    status: Literal["draft", "pending_account_lead", "approved", "superseded"] = "draft"
    work_mode: Literal["on-site", "off-site", "unknown"] = "unknown"
    location: str = ""
    headcount: int = 0
    stages_in_order: list[str] = Field(
        default_factory=lambda: [
            "Enrolled",
            "In training",
            "Training complete",
            "Certification (if required)",
            "Ready for interview",
            "Interviewed",
            "Shortlisted",
            "Offered",
            "Onboarded",
        ]
    )
    tracks: list[TrainingTrack] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list)
    requires_account_lead_approval: bool = False
    rule_findings: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class TrackProgress(BaseModel):
    skill: SkillType
    sessions_held: int = 0
    sessions_attended: int = 0
    test_score: int | None = None
    retest_score: int | None = None
    retest_used: bool = False
    test_missed_valid_reason: bool = False
    test_passed: bool = False
    cert_sat: bool = False
    cert_passed: bool = False
    track_completed: bool = False

    @property
    def attendance_pct(self) -> float:
        if self.sessions_held == 0:
            return 100.0
        return round((self.sessions_attended / self.sessions_held) * 100.0, 1)


class UncertainFlag(BaseModel):
    flag_id: str
    description: str
    source_file: str
    evidence: str
    created_day: str
    resolved: bool = False


class Trainee(BaseModel):
    trainee_id: str
    full_name: str
    phone: str = ""
    email: str = ""
    city: str = ""
    sourced_from: str = ""
    stage: AllowedStage = AllowedStage.ENROLLED
    track_progress: dict[str, TrackProgress] = Field(default_factory=dict)
    uncertain_flags: list[UncertainFlag] = Field(default_factory=list)
    no_contact_working_days: int = 0
    nudges_sent: int = 0
    trainee_paid_consent: bool = False
    drop_confirmed: bool = False
    last_update_day: str = ""


class UpdateEvent(BaseModel):
    event_id: str
    day_label: str
    event_type: Literal[
        "attendance",
        "test_result",
        "retest_result",
        "cert_result",
        "drop_written",
        "uncertain_note",
        "scope_change",
        "client_query",
        "medical_excuse",
        "no_contact",
        "other",
    ]
    trainee_ref: str = ""
    matched_trainee_id: str | None = None
    skill: SkillType | None = None
    batch_code: str = ""
    status_or_value: str = ""
    score: int | None = None
    is_uncertain: bool = False
    certainty_reason: str = ""
    source_file: str = ""
    evidence: str = ""
    confidence: float = 1.0


class Alert(BaseModel):
    alert_id: str
    severity: Literal["low", "medium", "high"]
    category: Literal["stuck", "at_risk", "rule_violation", "human_review", "scope_change"]
    trainee_id: str | None = None
    reason: str
    recommended_action: str
    day_label: str


class MessageDraft(BaseModel):
    draft_id: str
    recipient_type: Literal["trainee", "vendor", "client"]
    recipient_name: str
    recipient_contact: str
    subject: str
    body: str
    day_label: str
    approval_status: Literal["pending", "approved", "rejected"] = "pending"


class ApprovalDecision(BaseModel):
    target_type: Literal["plan", "message", "drop", "review_item"]
    target_id: str
    approved: bool
    reviewer: str
    notes: str = ""
    decided_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ReviewQueueItem(BaseModel):
    item_id: str
    source_agent: str
    reason: str
    raw_payload: Any
    source_file: str = ""
    day_label: str = ""
    resolved: bool = False


class TraceEntry(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    step: str
    actor: Literal["agent_1", "agent_2", "agent_3", "rules", "human", "orchestrator"]
    action: str
    details: str
    day_label: str = ""


class ProjectState(BaseModel):
    project_code: str
    active_plan: ProjectPlan
    plan_history: list[ProjectPlan] = Field(default_factory=list)
    trainees: dict[str, Trainee] = Field(default_factory=dict)
    processed_event_hashes: set[str] = Field(default_factory=set)
    processed_days: list[str] = Field(default_factory=list)
    alerts: list[Alert] = Field(default_factory=list)
    message_drafts: list[MessageDraft] = Field(default_factory=list)
    approvals: list[ApprovalDecision] = Field(default_factory=list)
    review_queue: list[ReviewQueueItem] = Field(default_factory=list)
    trace: list[TraceEntry] = Field(default_factory=list)