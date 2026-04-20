"""
MLOps Hub - Alert Manager
Unified alert management with multi-channel notifications and escalation policies.

Supports:
- Slack notifications
- Email alerts
- PagerDuty escalation
- Webhook callbacks

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import json
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum

import requests
from loguru import logger
from prometheus_client import Counter

from src.api.schemas import AlertChannel, AlertResponse, AlertRule, DriftReport, DriftSeverity
from src.core.config import settings


# ──────────────────────────────────────────────
# Prometheus Metrics
# ──────────────────────────────────────────────

ALERTS_SENT_TOTAL = Counter(
    "mlops_alerts_sent_total",
    "Total alerts sent",
    ["channel", "severity"],
)

ALERTS_FAILED_TOTAL = Counter(
    "mlops_alerts_failed_total",
    "Total failed alert deliveries",
    ["channel", "error_type"],
)


# ──────────────────────────────────────────────
# Alert Severity Levels
# ──────────────────────────────────────────────

class AlertPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AlertState(str, Enum):
    FIRING = "firing"
    RESOLVED = "resolved"
    ACKNOWLEDGED = "acknowledged"
    SILENCED = "silenced"
    ESCALATED = "escalated"


# ──────────────────────────────────────────────
# Alert Record
# ──────────────────────────────────────────────

@dataclass
class AlertRecord:
    """Record of a sent alert."""
    alert_id: str
    rule_name: str
    severity: AlertPriority
    message: str
    channels: List[AlertChannel]
    state: AlertState = AlertState.FIRING
    sent_at: datetime = field(default_factory=datetime.utcnow)
    acknowledged: bool = False
    acknowledged_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    escalation_level: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ──────────────────────────────────────────────
# Escalation Policy
# ──────────────────────────────────────────────

@dataclass
class EscalationPolicy:
    """
    Defines escalation rules for alerts.

    Escalation levels:
    1. First notification: Slack + Email
    2. 15 minutes unacknowledged: Add PagerDuty
    3. 30 minutes unacknowledged: Escalate to PagerDuty High priority
    4. 60 minutes unacknowledged: Critical escalation (all channels + management)
    """
    initial_channels: List[AlertChannel] = field(
        default_factory=lambda: [AlertChannel.SLACK, AlertChannel.EMAIL]
    )
    escalation_intervals_minutes: List[int] = field(
        default_factory=lambda: [15, 30, 60]
    )
    escalation_channels: List[List[AlertChannel]] = field(
        default_factory=lambda: [
            [AlertChannel.PAGERDUTY],
            [AlertChannel.PAGERDUTY, AlertChannel.EMAIL],
            [AlertChannel.PAGERDUTY, AlertChannel.EMAIL, AlertChannel.SLACK],
        ]
    )


# ──────────────────────────────────────────────
# Notification Channels
# ──────────────────────────────────────────────

class SlackNotifier:
    """Send alerts to Slack via webhook."""

    def __init__(self, webhook_url: str, channel: Optional[str] = None):
        self.webhook_url = webhook_url
        self.channel = channel

    def send(
        self,
        title: str,
        message: str,
        severity: AlertPriority = AlertPriority.MEDIUM,
        fields: Optional[Dict[str, str]] = None,
    ) -> bool:
        """Send a notification to Slack."""
        if not self.webhook_url:
            logger.warning("Slack webhook URL not configured")
            return False

        # Color based on severity
        color_map = {
            AlertPriority.LOW: "#36a64f",       # Green
            AlertPriority.MEDIUM: "#f2c744",    # Yellow
            AlertPriority.HIGH: "#f97316",      # Orange
            AlertPriority.CRITICAL: "#dc2626",  # Red
        }

        # Build attachment fields
        attachments = [{
            "color": color_map.get(severity, "#36a64f"),
            "title": f"{severity.value.upper()}: {title}",
            "text": message,
            "fields": [
                {"title": k, "value": v, "short": True}
                for k, v in (fields or {}).items()
            ],
            "footer": "MLOps Hub Alert",
            "footer_icon": "https://datasphereinnovation.fr/icon.png",
            "ts": int(datetime.utcnow().timestamp()),
        }]

        payload = {
            "attachments": attachments,
            "channel": self.channel,
        }

        try:
            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=10,
            )
            if response.status_code == 200:
                logger.info(f"Slack alert sent: {title}")
                ALERTS_SENT_TOTAL.labels(channel="slack", severity=severity.value).inc()
                return True
            else:
                logger.error(f"Slack alert failed: {response.status_code} - {response.text}")
                ALERTS_FAILED_TOTAL.labels(channel="slack", error_type="http_error").inc()
                return False
        except Exception as e:
            logger.error(f"Slack alert error: {e}")
            ALERTS_FAILED_TOTAL.labels(channel="slack", error_type="connection_error").inc()
            return False


class EmailNotifier:
    """Send alerts via email (SMTP)."""

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str,
        smtp_password: str,
        from_addr: str,
        to_addrs: List[str],
    ):
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user
        self.smtp_password = smtp_password
        self.from_addr = from_addr
        self.to_addrs = to_addrs

    def send(
        self,
        title: str,
        message: str,
        severity: AlertPriority = AlertPriority.MEDIUM,
        fields: Optional[Dict[str, str]] = None,
    ) -> bool:
        """Send an email alert."""
        if not self.smtp_host or not self.to_addrs:
            logger.warning("Email not properly configured")
            return False

        try:
            import smtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart

            msg = MIMEMultipart("alternative")
            msg["Subject"] = f"[MLOps Hub - {severity.value.upper()}] {title}"
            msg["From"] = self.from_addr
            msg["To"] = ", ".join(self.to_addrs)

            # Plain text body
            body = f"Severity: {severity.value.upper()}\n"
            body += f"Time: {datetime.utcnow().isoformat()}\n"
            body += f"\n{message}\n"

            if fields:
                body += "\nDetails:\n"
                for k, v in fields.items():
                    body += f"  {k}: {v}\n"

            body += "\n\n---\nMLOps Hub - DataSphere Innovation\nhttps://datasphereinnovation.fr"

            msg.attach(MIMEText(body, "plain"))

            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                if self.smtp_port == 587:
                    server.starttls()
                if self.smtp_user and self.smtp_password:
                    server.login(self.smtp_user, self.smtp_password)
                server.sendmail(self.from_addr, self.to_addrs, msg.as_string())

            logger.info(f"Email alert sent: {title}")
            ALERTS_SENT_TOTAL.labels(channel="email", severity=severity.value).inc()
            return True

        except Exception as e:
            logger.error(f"Email alert error: {e}")
            ALERTS_FAILED_TOTAL.labels(channel="email", error_type="smtp_error").inc()
            return False


class PagerDutyNotifier:
    """Send alerts to PagerDuty via Events API v2."""

    def __init__(self, routing_key: str):
        self.routing_key = routing_key
        self.api_url = "https://events.pagerduty.com/v2/enqueue"

    def send(
        self,
        title: str,
        message: str,
        severity: AlertPriority = AlertPriority.MEDIUM,
        fields: Optional[Dict[str, str]] = None,
        dedup_key: Optional[str] = None,
    ) -> bool:
        """Send an alert to PagerDuty."""
        if not self.routing_key:
            logger.warning("PagerDuty routing key not configured")
            return False

        severity_map = {
            AlertPriority.LOW: "info",
            AlertPriority.MEDIUM: "warning",
            AlertPriority.HIGH: "error",
            AlertPriority.CRITICAL: "critical",
        }

        payload = {
            "routing_key": self.routing_key,
            "event_action": "trigger",
            "dedup_key": dedup_key or f"mlops-hub-{title}-{int(time.time())}",
            "payload": {
                "summary": title,
                "severity": severity_map.get(severity, "warning"),
                "source": "mlops-hub",
                "component": "drift-detection",
                "custom_details": {
                    "message": message,
                    **(fields or {}),
                },
            },
        }

        try:
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=10,
                headers={"Content-Type": "application/json"},
            )
            if response.status_code == 202:
                logger.info(f"PagerDuty alert sent: {title}")
                ALERTS_SENT_TOTAL.labels(channel="pagerduty", severity=severity.value).inc()
                return True
            else:
                logger.error(f"PagerDuty alert failed: {response.status_code}")
                ALERTS_FAILED_TOTAL.labels(channel="pagerduty", error_type="api_error").inc()
                return False
        except Exception as e:
            logger.error(f"PagerDuty alert error: {e}")
            ALERTS_FAILED_TOTAL.labels(channel="pagerduty", error_type="connection_error").inc()
            return False


class WebhookNotifier:
    """Generic webhook notifier for custom integrations."""

    def __init__(self, webhook_url: str, headers: Optional[Dict[str, str]] = None):
        self.webhook_url = webhook_url
        self.headers = headers or {"Content-Type": "application/json"}

    def send(
        self,
        title: str,
        message: str,
        severity: AlertPriority = AlertPriority.MEDIUM,
        fields: Optional[Dict[str, str]] = None,
    ) -> bool:
        """Send a webhook notification."""
        payload = {
            "title": title,
            "message": message,
            "severity": severity.value,
            "timestamp": datetime.utcnow().isoformat(),
            "source": "mlops-hub",
            "fields": fields or {},
        }

        try:
            response = requests.post(
                self.webhook_url,
                json=payload,
                headers=self.headers,
                timeout=10,
            )
            return response.status_code < 400
        except Exception as e:
            logger.error(f"Webhook alert error: {e}")
            return False


# ──────────────────────────────────────────────
# Alert Manager
# ──────────────────────────────────────────────

class AlertManager:
    """
    Unified alert management system.

    Manages alert rules, routes alerts to appropriate channels,
    handles escalation policies, and tracks alert lifecycle.
    """

    def __init__(self):
        self._rules: Dict[str, AlertRule] = {}
        self._alert_history: List[AlertRecord] = []
        self._cooldown: Dict[str, datetime] = {}  # rule_name -> last fired
        self._max_history = 1000

        # Initialize notifiers
        self._notifiers: Dict[AlertChannel, Any] = {
            AlertChannel.SLACK: SlackNotifier(
                webhook_url=settings.slack_webhook_url,
                channel=settings.slack_channel,
            ),
            AlertChannel.EMAIL: EmailNotifier(
                smtp_host=settings.smtp_host,
                smtp_port=settings.smtp_port,
                smtp_user=settings.smtp_user,
                smtp_password=settings.smtp_password,
                from_addr=settings.alert_email_from,
                to_addrs=[settings.alert_email_to],
            ),
            AlertChannel.PAGERDUTY: PagerDutyNotifier(
                routing_key=settings.pagerduty_routing_key,
            ),
        }

        # Escalation policy
        self.escalation_policy = EscalationPolicy()

        # Load default rules
        self._load_default_rules()

        logger.info("AlertManager initialized")

    def _load_default_rules(self):
        """Load default alert rules."""
        default_rules = [
            AlertRule(
                name="high_drift_detected",
                description="Alert when high drift is detected in model features",
                metric_name="drift_psi",
                condition=">=",
                threshold=0.25,
                severity=DriftSeverity.HIGH,
                channels=[AlertChannel.SLACK, AlertChannel.EMAIL],
                enabled=True,
                cooldown_minutes=30,
            ),
            AlertRule(
                name="critical_drift_detected",
                description="Alert when critical drift requires immediate retraining",
                metric_name="drift_psi",
                condition=">=",
                threshold=0.5,
                severity=DriftSeverity.CRITICAL,
                channels=[AlertChannel.SLACK, AlertChannel.EMAIL, AlertChannel.PAGERDUTY],
                enabled=True,
                cooldown_minutes=15,
            ),
            AlertRule(
                name="model_accuracy_drop",
                description="Alert when model accuracy drops below threshold",
                metric_name="model_accuracy",
                condition="<=",
                threshold=0.75,
                severity=DriftSeverity.HIGH,
                channels=[AlertChannel.SLACK, AlertChannel.EMAIL],
                enabled=True,
                cooldown_minutes=60,
            ),
            AlertRule(
                name="high_error_rate",
                description="Alert when prediction error rate exceeds threshold",
                metric_name="prediction_error_rate",
                condition=">=",
                threshold=0.1,
                severity=DriftSeverity.HIGH,
                channels=[AlertChannel.SLACK, AlertChannel.PAGERDUTY],
                enabled=True,
                cooldown_minutes=15,
            ),
            AlertRule(
                name="high_latency",
                description="Alert when prediction latency exceeds p99 threshold",
                metric_name="prediction_latency_p99",
                condition=">=",
                threshold=2.0,  # 2 seconds
                severity=DriftSeverity.MEDIUM,
                channels=[AlertChannel.SLACK],
                enabled=True,
                cooldown_minutes=30,
            ),
            AlertRule(
                name="pipeline_failure",
                description="Alert when a training pipeline fails",
                metric_name="pipeline_status",
                condition="==",
                threshold=1.0,  # 1 = failed
                severity=DriftSeverity.HIGH,
                channels=[AlertChannel.SLACK, AlertChannel.EMAIL],
                enabled=True,
                cooldown_minutes=10,
            ),
        ]

        for rule in default_rules:
            self._rules[rule.name] = rule

    def add_rule(self, rule: AlertRule) -> AlertRule:
        """Add a new alert rule."""
        self._rules[rule.name] = rule
        logger.info(f"Alert rule added: {rule.name}")
        return rule

    def remove_rule(self, rule_name: str) -> bool:
        """Remove an alert rule."""
        if rule_name in self._rules:
            del self._rules[rule_name]
            logger.info(f"Alert rule removed: {rule_name}")
            return True
        return False

    def get_rules(self, enabled_only: bool = True) -> List[AlertRule]:
        """Get all alert rules."""
        rules = list(self._rules.values())
        if enabled_only:
            rules = [r for r in rules if r.enabled]
        return rules

    def evaluate_rule(self, rule: AlertRule, value: float) -> bool:
        """Evaluate if a metric value triggers the alert rule."""
        if not rule.enabled:
            return False

        # Check cooldown
        if rule.name in self._cooldown:
            last_fired = self._cooldown[rule.name]
            cooldown_end = last_fired + timedelta(minutes=rule.cooldown_minutes)
            if datetime.utcnow() < cooldown_end:
                return False

        # Evaluate condition
        triggered = False
        if rule.condition == ">=":
            triggered = value >= rule.threshold
        elif rule.condition == ">":
            triggered = value > rule.threshold
        elif rule.condition == "<=":
            triggered = value <= rule.threshold
        elif rule.condition == "<":
            triggered = value < rule.threshold
        elif rule.condition == "==":
            triggered = abs(value - rule.threshold) < 1e-9

        if triggered:
            self._cooldown[rule.name] = datetime.utcnow()

        return triggered

    def send_alert(
        self,
        rule_name: str,
        message: str,
        severity: AlertPriority = AlertPriority.MEDIUM,
        fields: Optional[Dict[str, str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[AlertRecord]:
        """
        Send an alert through configured channels.

        Args:
            rule_name: Name of the triggering rule
            message: Alert message
            severity: Alert severity
            fields: Additional fields for the notification
            metadata: Additional metadata to store with the alert

        Returns:
            AlertRecord if alert was sent, None if suppressed
        """
        rule = self._rules.get(rule_name)
        if not rule:
            logger.warning(f"Unknown alert rule: {rule_name}")
            rule = AlertRule(
                name=rule_name,
                description=message,
                metric_name="custom",
                condition=">",
                threshold=0,
                severity=DriftSeverity.MEDIUM,
                channels=[AlertChannel.SLACK],
            )

        # Create alert record
        alert = AlertRecord(
            alert_id=str(uuid.uuid4())[:8],
            rule_name=rule_name,
            severity=severity,
            message=message,
            channels=rule.channels,
            metadata=metadata or {},
        )

        # Send through each configured channel
        sent_count = 0
        for channel in rule.channels:
            notifier = self._notifiers.get(channel)
            if notifier:
                success = notifier.send(
                    title=f"[{rule_name}] {message}",
                    message=message,
                    severity=severity,
                    fields=fields,
                )
                if success:
                    sent_count += 1

        if sent_count > 0:
            logger.info(
                f"Alert sent via {sent_count}/{len(rule.channels)} channels: "
                f"{rule_name} ({severity.value})"
            )
        else:
            logger.warning(f"Alert not sent (no channels configured): {rule_name}")

        # Store in history
        self._alert_history.append(alert)
        if len(self._alert_history) > self._max_history:
            self._alert_history = self._alert_history[-self._max_history:]

        return alert

    def send_drift_alert(self, report: DriftReport) -> Optional[AlertRecord]:
        """
        Send a formatted drift alert based on a drift report.

        Automatically determines severity and builds a formatted message.
        """
        severity = AlertPriority.MEDIUM
        if report.overall_severity in (DriftSeverity.HIGH, DriftSeverity.CRITICAL):
            severity = AlertPriority.HIGH
        if report.overall_severity == DriftSeverity.CRITICAL:
            severity = AlertPriority.CRITICAL

        title = f"Drift detected: {report.model_name}"
        message = (
            f"Model: {report.model_name} (v{report.model_version})\n"
            f"Severity: {report.overall_severity.value}\n"
            f"Drifted features: {len(report.drifted_features)}/{report.summary.get('total_features_checked', 0)}\n"
            f"Max PSI: {report.summary.get('max_psi', 0):.4f}\n"
            f"\n{report.recommendation}"
        )

        fields = {
            "model_name": report.model_name,
            "model_version": report.model_version or "unknown",
            "severity": report.overall_severity.value,
            "drifted_features": ", ".join(report.drifted_features[:5]),
            "max_psi": f"{report.summary.get('max_psi', 0):.4f}",
        }

        # Determine which rule to use
        rule_name = "high_drift_detected"
        if report.overall_severity == DriftSeverity.CRITICAL:
            rule_name = "critical_drift_detected"

        return self.send_alert(
            rule_name=rule_name,
            message=message,
            severity=severity,
            fields=fields,
            metadata={"drift_report": report.model_dump()},
        )

    def get_recent_alerts(
        self,
        severity: Optional[str] = None,
        limit: int = 50,
    ) -> List[AlertResponse]:
        """Get recent alert history."""
        alerts = self._alert_history

        if severity:
            alerts = [a for a in alerts if a.severity.value == severity]

        alerts = sorted(alerts, key=lambda a: a.sent_at, reverse=True)
        alerts = alerts[:limit]

        return [
            AlertResponse(
                alert_id=a.alert_id,
                rule_name=a.rule_name,
                severity=DriftSeverity(a.severity.value),
                message=a.message,
                channels=a.channels,
                sent_at=a.sent_at,
                acknowledged=a.acknowledged,
            )
            for a in alerts
        ]

    def acknowledge_alert(self, alert_id: str) -> bool:
        """Acknowledge an alert."""
        for alert in self._alert_history:
            if alert.alert_id == alert_id:
                alert.acknowledged = True
                alert.acknowledged_at = datetime.utcnow()
                alert.state = AlertState.ACKNOWLEDGED
                logger.info(f"Alert acknowledged: {alert_id}")
                return True
        return False

    def resolve_alert(self, alert_id: str) -> bool:
        """Mark an alert as resolved."""
        for alert in self._alert_history:
            if alert.alert_id == alert_id:
                alert.state = AlertState.RESOLVED
                alert.resolved_at = datetime.utcnow()
                logger.info(f"Alert resolved: {alert_id}")

                # Send resolution notification
                for channel in alert.channels:
                    notifier = self._notifiers.get(channel)
                    if notifier:
                        notifier.send(
                            title=f"[RESOLVED] {alert.rule_name}",
                            message=f"Alert {alert_id} has been resolved.",
                            severity=AlertPriority.LOW,
                        )
                return True
        return False
