"""Weekly model decay check (src/models/flow/monitor.py).

- check_decay: scores each variant's champion on the holdout precincts' newest counts against
  its holdout error at training, and logs it to MLflow (experiment stoa-flow-monitor). When a
  variant has decayed past flow.monitor.max_increase (configs/models.yaml) it emails the team.
  It exits 99, which marks the task skipped and skips the retrain, unless a retrain is due: a
  variant decayed and no training run started within cooldown_days.
- retrain: triggers stoa_train. That promotes a new model only if it beats the champion, so a
  decay-triggered retrain can't put a worse model in service.

Runs Monday 06:00 UTC, after the daily stoa_pipeline run (00:00 UTC) has added the new counts.
"""

import os
from datetime import UTC, datetime

from airflow.providers.smtp.notifications.smtp import SmtpNotifier
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import dag, task

STOA = "cd /opt/stoa && python -m"

# The same alert as stoa_pipeline: email the team when a task fails.
ALERT_EMAILS = [
    e.strip() for e in os.environ.get("STOA_ALERT_EMAILS", "").split(",") if e.strip()
]
on_failure_alert = (
    [
        SmtpNotifier(
            to=ALERT_EMAILS,
            from_email=os.environ.get("STOA_SMTP_USER"),
            subject="[Stoa] {{ dag.dag_id }}: {{ ti.task_id }} failed",
            html_content=(
                "<p>Task <b>{{ ti.task_id }}</b> in <b>{{ dag.dag_id }}</b> failed after "
                "{{ ti.try_number }} tries.</p>"
                "<p>Run: {{ run_id }}</p>"
                '<p><a href="{{ ti.log_url }}">Open the log</a></p>'
            ),
        )
    ]
    if ALERT_EMAILS
    else []
)


@dag(
    dag_id="stoa_monitor",
    description="Check the champion for decay and retrain when it has",
    start_date=datetime(2026, 11, 1, tzinfo=UTC),
    schedule="0 6 * * 1",
    catchup=False,
    max_active_runs=1,
    tags=["stoa", "models", "monitoring"],
    default_args={"retries": 0, "on_failure_callback": on_failure_alert},
)
def stoa_monitor():
    @task.bash(skip_on_exit_code=99)  # 99: no retrain due
    def check_decay():
        return f"{STOA} src.models.flow.monitor --retrain-exit"

    retrain = TriggerDagRunOperator(task_id="retrain", trigger_dag_id="stoa_train")

    check_decay() >> retrain


stoa_monitor()
