"""Email the team from GitHub Actions: a model deployed, a deploy failed, a retrain started.

    python -m src.pipeline.ci_notify deployed  --release R --live-release L ...
    python -m src.pipeline.ci_notify deploy-failed --release R --live-release L ...
    python -m src.pipeline.ci_notify retrain-triggered --event push --commit C ...

Rubric (deployment, 5.5): notify when retraining is triggered and when a new model is
deployed. The VM's own emails cover the rest: stoa_pipeline's decay trigger emails
"Retraining triggered (decay)" (src/models/flow/retrain_trigger.py), and stoa_train emails
its result (src/models/flow/notify.py). These are the ones only GitHub Actions knows about:
.github/workflows/deploy-api.yml (deployed, failed) and train.yml (a retrain from a code
change, the monthly schedule or a manual run).

Sent through src/pipeline/alerts.py, so the same recipients and Gmail account as every other
Stoa email. The workflow passes the repo secrets STOA_ALERT_EMAILS, STOA_SMTP_USER and
STOA_SMTP_PASSWORD; without them nothing is sent and the step still passes. Standard library
only, so the workflow runs it without installing the project. Never fails: an email is a
report, not a result.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from src.pipeline import alerts

log = logging.getLogger("stoa.pipeline")

VARIANTS = ("rich", "portable")
EVENTS = {
    "push": "a code change pushed to main",
    "schedule": "the scheduled check",
    "workflow_dispatch": "a manual run or a newly published release",
}
TRAIN_EVENTS = {
    "push": "code change",
    "schedule": "monthly",
    "workflow_dispatch": "by hand",
}


def use_ci_smtp() -> None:
    """Build the smtp_default connection alerts.py reads from STOA_SMTP_USER/PASSWORD, the
    same Gmail login docker-compose.yaml builds it from on the VM."""
    if os.environ.get("AIRFLOW_CONN_SMTP_DEFAULT"):
        return
    user = os.environ.get("STOA_SMTP_USER", "")
    if not user:
        return
    os.environ["AIRFLOW_CONN_SMTP_DEFAULT"] = json.dumps(
        {
            "conn_type": "smtp",
            "host": "smtp.gmail.com",
            "port": 587,
            "login": user,
            "password": os.environ.get("STOA_SMTP_PASSWORD", ""),
        }
    )


def load_release(path: str | None) -> dict[str, Any]:
    """release.json of the deployed release (src/serving/publish.py), or {} if unreadable."""
    if not path:
        return {}
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def model_label(release: dict[str, Any], variant: str) -> str:
    m = release.get("models", {}).get(variant, {})
    if m.get("name") and m.get("version"):
        return f"{m['name']} v{m['version']}"
    return f"{variant} (unknown version)"


def versions_of(name: str) -> dict[str, str]:
    """{"rich": "3", "portable": "3"} from a release name (rich-v3_portable-v3_t1a2b3c4d)."""
    out = {}
    for part in (name or "").split("_"):
        variant, _, version = part.partition("-v")
        if variant in VARIANTS and version.isdigit():
            out[variant] = version
    return out


def row(label: str, value: str) -> str:
    return f"<tr><td><b>{html.escape(label)}</b></td><td>{value}</td></tr>"


def code(text: str) -> str:
    return f"<code>{html.escape(text)}</code>"


def link(url: str, text: str | None = None) -> str:
    return f'<a href="{html.escape(url, quote=True)}">{html.escape(text or url)}</a>'


def deployed(a: argparse.Namespace) -> tuple[str, str]:
    release = load_release(a.release_json)
    new_v, old_v = versions_of(a.release), versions_of(a.live_release)
    changed = [v for v in VARIANTS if new_v.get(v) != old_v.get(v)]
    if not a.live_release:
        subject = "[Stoa] Prediction API deployed: " + ", ".join(
            model_label(release, v) for v in VARIANTS
        )
        what = "This is the first deployment of the prediction API."
    elif changed:
        subject = "[Stoa] New model deployed: " + ", ".join(
            model_label(release, v) for v in changed
        )
        what = "A new champion is now serving predictions."
    elif a.release != a.live_release:
        subject = "[Stoa] Prediction API redeployed (refreshed tables, same models)"
        what = "The same models, with refreshed feature tables."
    else:
        subject = "[Stoa] Prediction API redeployed (code change, same models)"
        what = "The same release, rebuilt from newer code."
    rows = [
        row("Release", f"{code(a.live_release or 'none')} &rarr; {code(a.release)}"),
    ]
    for v in VARIANTS:
        m = release.get("models", {}).get(v, {})
        metrics = m.get("metrics", {})
        extra = ""
        if "log_mae_holdout" in metrics:
            extra = f" (holdout log MAE {metrics['log_mae_holdout']:.3f})"
        was = f"v{old_v[v]} &rarr; " if v in old_v and old_v[v] != new_v.get(v) else ""
        rows.append(
            row(
                f"{v.capitalize()} model",
                f"{was}{code(model_label(release, v))}{extra}",
            )
        )
    rows += [
        row(
            "Revision",
            f"{code(a.previous_revision or 'none')} &rarr; {code(a.revision)}",
        ),
        row("URL", link(a.url)),
        row("Commit", code(a.commit)),
        row("Triggered by", html.escape(EVENTS.get(a.event, a.event))),
    ]
    body = (
        f"<p>{html.escape(what)} It passed its smoke test before and after taking "
        "traffic.</p>"
        f"<table>{''.join(rows)}</table>"
        f"<p>Run: {link(a.run_url)}</p>"
        "<p>To roll back: <code>ops/gcp/rollback_api.sh</code> (docs/api/deployment.md). "
        "Predictions are planning guidance, not a measured count.</p>"
    )
    return subject, body


def deploy_failed(a: argparse.Namespace) -> tuple[str, str]:
    subject = f"[Stoa] Prediction API deploy failed: {a.release}"
    if a.previous_revision:
        serving = (
            f"Nothing changed for users: {code(a.previous_revision)} "
            f"(release {code(a.live_release or 'unknown')}) still serves all traffic. "
            "If the live check failed after the switch, traffic was moved back to it."
        )
    else:
        serving = "This was the first deployment, so the API may not be serving."
    body = (
        f"<p>Deploying {code(a.release)} failed. {serving}</p>"
        f"<table>{row('Revision tried', code(a.revision or 'not created'))}"
        f"{row('Commit', code(a.commit))}"
        f"{row('Triggered by', html.escape(EVENTS.get(a.event, a.event)))}</table>"
        f"<p>Run (the failing step's log says why): {link(a.run_url)}</p>"
        "<p>The scheduled check retries this release every 6 hours until it is fixed "
        "or CURRENT moves.</p>"
    )
    return subject, body


def retrain_triggered(a: argparse.Namespace) -> tuple[str, str]:
    why = TRAIN_EVENTS.get(a.event, a.event)
    subject = f"[Stoa] Retraining triggered ({why})"
    detail = {
        "push": f"Model code changed on main ({code(a.commit)}"
        + (f": {html.escape(a.message)}" if a.message else "")
        + ").",
        "schedule": "The monthly retrain on new counts.",
        "workflow_dispatch": f"Started by hand by {html.escape(a.actor or 'someone')}.",
    }.get(a.event, f"Event: {html.escape(a.event)}.")
    tune = " with an Optuna search first (adds hours)" if a.tune else ""
    body = (
        f"<p>{detail} stoa_train is queued on the VM{tune}.</p>"
        "<p>It promotes a new model only if it beats the current champion, and emails the "
        "result when it ends (a few hours). A promoted model is then published and deployed "
        "to the prediction API automatically.</p>"
        f"<p>Run: {link(a.run_url)}</p>"
    )
    return subject, body


def train_failed(a: argparse.Namespace) -> tuple[str, str]:
    why = TRAIN_EVENTS.get(a.event, a.event)
    subject = f"[Stoa] Retraining could not be started ({why})"
    body = (
        "<p>The training workflow couldn't start stoa_train on the VM (the VM didn't start, "
        "SSH failed, or another run stayed active too long). Nothing was trained.</p>"
        f"<p>Run (the log says why): {link(a.run_url)}</p>"
    )
    return subject, body


KINDS = {
    "deployed": deployed,
    "deploy-failed": deploy_failed,
    "retrain-triggered": retrain_triggered,
    "train-failed": train_failed,
}


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=sorted(KINDS))
    ap.add_argument("--release", default="")
    ap.add_argument("--live-release", default="")
    ap.add_argument("--release-json", default="")
    ap.add_argument("--revision", default="")
    ap.add_argument("--previous-revision", default="")
    ap.add_argument("--url", default="")
    ap.add_argument("--commit", default="")
    ap.add_argument("--message", default="")
    ap.add_argument("--actor", default="")
    ap.add_argument("--event", default="")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--run-url", default="")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        a = parse(argv)
        subject, body = KINDS[a.kind](a)
        use_ci_smtp()
        alerts.send_email(subject, body, what=f"the {a.kind} email")
    except SystemExit:
        raise
    except Exception:  # an email never fails the workflow
        log.exception("could not build or send the email")
    return 0


if __name__ == "__main__":
    sys.exit(main())
