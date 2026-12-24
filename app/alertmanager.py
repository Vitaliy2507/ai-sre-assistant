import re
from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from app.agent import InvestigationRequest
from app.llm import DataSanitizer

Status = Literal["firing", "resolved"]
Name = Annotated[str, Field(min_length=1, max_length=253, pattern=r"\S")]
Text = Annotated[str, Field(max_length=8192)]
Labels = Annotated[dict[Name, Annotated[str, Field(max_length=1024)]], Field(max_length=64)]
Annotations = Annotated[dict[Name, Text], Field(max_length=32)]
Key = tuple[str, str]
_SELF_ALERTS = {"aiservicedown", "highllmerrorrate", "highllmlatency"}
_TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.(\d{1,9}))?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)")
_SANITIZER = DataSanitizer()


class InvalidAlertText(ValueError):
    """The supplied text cannot be safely sanitized."""


class Alert(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    status: Status
    labels: Labels
    annotations: Annotations = Field(default_factory=dict)
    fingerprint: Name
    startsAt: str
    endsAt: AwareDatetime | None = None
    generatorURL: Text = ""

    @field_validator("startsAt")
    @classmethod
    def validate_start(cls, value: str) -> str:
        if not _TIMESTAMP.fullmatch(value):
            raise ValueError("Expected RFC3339 timestamp with timezone")
        try:
            datetime.fromisoformat(value).astimezone(timezone.utc)
        except OverflowError as exc:
            raise ValueError("Timestamp outside UTC range") from exc
        return value

    @property
    def key(self) -> Key:
        # Go timestamps can carry three more fractional digits than datetime.
        fraction = _TIMESTAMP.fullmatch(self.startsAt).group(1) or ""
        utc = datetime.fromisoformat(self.startsAt).astimezone(timezone.utc)
        normalized = utc.replace(tzinfo=None).isoformat(timespec="seconds")
        return self.fingerprint, normalized + "." + fraction.ljust(9, "0") + "Z"

    def eligible(self) -> bool:
        if self.status != "firing" or self.labels.get("ai_investigation") != "true":
            return False
        if self.labels.get("alertname", "").strip().casefold() in _SELF_ALERTS:
            return False
        for field in ("service", "job", "app", "deployment", "pod", "container",
                      "app_kubernetes_io_name", "app.kubernetes.io/name"):
            name = self.labels.get(field, "").strip().lower().replace("_", "-")
            if "ai-sre-assistant" in name:
                return False
        return True

    def request(self) -> InvestigationRequest:
        service = self.labels.get("service") or self.labels.get("job")
        details = [self.labels.get("alertname"), self.annotations.get("summary"),
                   self.annotations.get("description")]
        description = " | ".join(part for part in details if part and part.strip())
        try:
            return InvestigationRequest(
                description=_SANITIZER.sanitize_text(description[:8192] or "Alertmanager firing alert"),
                service=_SANITIZER.sanitize_text(service[:253]) if service else None,
            )
        except (ValueError, RecursionError):
            raise InvalidAlertText from None


class Notification(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    version: Literal["4"]
    status: Status
    alerts: list[Alert] = Field(min_length=1, max_length=100)
    receiver: Text = ""
    notification_reason: Text = ""
    routeLabels: Labels = Field(default_factory=dict)
    groupKey: Text = ""
    groupLabels: Labels = Field(default_factory=dict)
    commonLabels: Labels = Field(default_factory=dict)
    commonAnnotations: Annotations = Field(default_factory=dict)
    externalURL: Text = ""
    truncatedAlerts: int = Field(default=0, strict=True, ge=0, le=2**64 - 1)


class Summary(BaseModel):
    accepted: int = 0
    duplicate: int = 0
    ignored: int = 0
    rejected: int = 0
