"""Train, select, gate and register the flow model (src/models/flow/).

Monthly, and on demand. It trains on the hourly table stoa_pipeline last built, so trigger it
after a good stoa_pipeline run. Runs and models go to the MLflow service in docker-compose.yaml
(MLFLOW_TRACKING_URI). See docs/models/flow_model.md.

- train_candidates: every candidate architecture and the baseline ladder on the location
  folds (with tune = true, an Optuna search per family first; otherwise with the parameters
  the last run used, from data/models);
- select_model: the bias check on the shortlist, the interval models, the final fit, and the
  holdout precincts;
- check_gates: fails the run when the rich model doesn't beat Space Syntax by 10% or its 80%
  intervals miss 75-85% coverage, so nothing below the bar is registered;
- register_model: registers both variants and moves `champion` to them (the version it
  replaces becomes `previous`, for `src.models.flow.registry --rollback`). A new version
  worse than the current champion is registered as `challenger` and not served. A run whose
  `reason` is "decay" (set by stoa_pipeline's retrain trigger) may also replace the champion
  when it is clearly better on the recent holdout window (src/models/flow/registry.py);
- publish_champion: exports the champions and the API's tables to the bucket as a serving
  release (src/serving/publish.py); when it is new, deploy-api.yml redeploys the prediction
  API on Cloud Run with it (docs/api/deployment.md);
- notify_team: emails the team what was registered and promoted (a failed gate emails the
  reasons from check_gates; any failed task sends the failure email).
"""

import os
from datetime import UTC, datetime

from airflow.providers.smtp.notifications.smtp import SmtpNotifier
from airflow.sdk import Param, dag, task

STOA = "cd /opt/stoa && python -m"
REASONS = ("routine", "decay", "drift")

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
    dag_id="stoa_train",
    description="Train, select, gate and register the flow model",
    start_date=datetime(2026, 11, 1, tzinfo=UTC),
    # CLAUDE.md, "Retrain": monthly on new counts.
    schedule="@monthly",
    catchup=False,
    max_active_runs=1,
    tags=["stoa", "models"],
    # No retries: training fails the same way twice, and a failed gate is a result.
    default_args={"retries": 0, "on_failure_callback": on_failure_alert},
    params={
        "tune": Param(
            False,
            type="boolean",
            description="Run an Optuna search per candidate family before training.",
        ),
        # Set by stoa_pipeline's retrain trigger (src/models/flow/retrain_trigger.py). A
        # "decay" run may also replace the champion on the recent holdout window
        # (src/models/flow/registry.py); the others use the usual comparison only.
        "reason": Param(
            "routine",
            enum=list(REASONS),
            description="Why this run started: routine, decay or drift.",
        ),
    },
)
def stoa_train():
    @task.bash
    def train_candidates(params=None):
        # Without a search, reuse the parameters the last run used (its candidates.json in
        # data/models), so a later search carries over to the monthly retrain. A variant
        # with no earlier run uses the searched values in configs/models.yaml (`tuned`).
        if params and params.get("tune"):
            return f"{STOA} src.models.flow.train --variant both --tune"
        return f"{STOA} src.models.flow.train --variant both --params-from data/models"

    @task.bash
    def select_model():
        return f"{STOA} src.models.flow.select --variant both"

    @task.bash
    def mitigate_bias():
        # Retrains the selected model with reweighted rows and calibrates it, scored on the
        # same slices (src/models/flow/mitigate.py; about 20 minutes for both variants).
        return f"{STOA} src.models.flow.mitigate --variant both"

    @task.bash
    def check_gates():
        return f"{STOA} src.models.flow.registry --check"

    @task.bash
    def register_model(params=None):
        reason = (params or {}).get("reason", "routine")
        if reason not in REASONS:  # never put unchecked conf text in a shell command
            reason = "routine"
        return f"{STOA} src.models.flow.registry --promote --reason {reason}"

    @task.bash
    def publish_champion():
        # Export the champions and the API's tables as a serving release in the bucket
        # (src/serving/publish.py); a moved CURRENT makes deploy-api.yml redeploy the API.
        # A no-op when the champions and tables haven't changed.
        return f"{STOA} src.serving.publish"

    @task.bash
    def run_simulation():
        return (
            f"{STOA} src.simulation.marauders_map.predict && "
            f"{STOA} src.simulation.marauders_chronicle.render"
        )

    @task.bash
    def build_dashboard():
        return f"{STOA} src.dashboard.build --sim-root data/simulation"

    @task.bash
    def notify_team():
        return f"{STOA} src.models.flow.notify"

    registered = (
        train_candidates()
        >> select_model()
        >> mitigate_bias()
        >> check_gates()
        >> register_model()
    )
    # Publishing and the simulation both follow registration, side by side, so a bucket
    # error in publish_champion doesn't skip the simulation and dashboard (its failure
    # email still goes out); the team email waits for both.
    notify = notify_team()
    registered >> publish_champion() >> notify
    registered >> run_simulation() >> build_dashboard() >> notify


stoa_train()
