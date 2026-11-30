"""The emails GitHub Actions sends (src/pipeline/ci_notify.py): subjects, bodies, settings."""

from __future__ import annotations

import json

import pytest

from src.pipeline import alerts
from src.pipeline import ci_notify as cn


@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr(
        alerts, "send_email", lambda s, b, what="": out.append((s, b)) or True
    )
    return out


@pytest.fixture
def release_json(tmp_path):
    p = tmp_path / "release.json"
    p.write_text(
        json.dumps(
            {
                "models": {
                    "rich": {
                        "name": "stoa-flow-rich",
                        "version": "4",
                        "metrics": {"log_mae_holdout": 0.8512},
                    },
                    "portable": {"name": "stoa-flow-portable", "version": "3"},
                }
            }
        )
    )
    return str(p)


def deploy_args(release_json, release, live):
    return [
        "--release", release, "--live-release", live, "--release-json", release_json,
        "--revision", "stoa-api-00002-abc", "--previous-revision", "stoa-api-00001-xyz",
        "--url", "https://stoa-api.example.run.app", "--commit", "abc1234",
        "--event", "workflow_dispatch", "--run-url", "https://github.com/run/1",
    ]  # fmt: skip


def test_a_new_champion_names_the_models_that_changed(sent, release_json):
    cn.main(
        ["deployed"]
        + deploy_args(release_json, "rich-v4_portable-v3_t1", "rich-v3_portable-v3_t0")
    )
    subject, body = sent[0]
    assert subject == "[Stoa] New model deployed: stoa-flow-rich v4"
    assert "v3 &rarr; <code>stoa-flow-rich v4</code>" in body
    assert "0.851" in body and "stoa-api-00001-xyz" in body
    assert "rollback_api.sh" in body


def test_same_models_new_tables_or_code_say_so(sent, release_json):
    cn.main(
        ["deployed"]
        + deploy_args(release_json, "rich-v4_portable-v3_t1", "rich-v4_portable-v3_t0")
    )
    cn.main(
        ["deployed"]
        + deploy_args(release_json, "rich-v4_portable-v3_t1", "rich-v4_portable-v3_t1")
    )
    assert (
        sent[0][0] == "[Stoa] Prediction API redeployed (refreshed tables, same models)"
    )
    assert sent[1][0] == "[Stoa] Prediction API redeployed (code change, same models)"


def test_first_deploy_names_both_models(sent, release_json):
    cn.main(["deployed"] + deploy_args(release_json, "rich-v4_portable-v3_t1", ""))
    assert sent[0][0] == (
        "[Stoa] Prediction API deployed: stoa-flow-rich v4, stoa-flow-portable v3"
    )


def test_failed_deploy_says_the_old_revision_still_serves(sent, release_json):
    cn.main(
        ["deploy-failed"]
        + deploy_args(release_json, "rich-v4_portable-v3_t1", "rich-v3_portable-v3_t0")
    )
    subject, body = sent[0]
    assert subject == "[Stoa] Prediction API deploy failed: rich-v4_portable-v3_t1"
    assert "stoa-api-00001-xyz" in body and "still serves all traffic" in body


@pytest.mark.parametrize(
    "event, words",
    [
        ("push", "(code change)"),
        ("schedule", "(monthly)"),
        ("workflow_dispatch", "(by hand)"),
    ],
)
def test_retrain_subject_says_what_started_it(sent, event, words):
    cn.main(["retrain-triggered", "--event", event, "--commit", "abc1234"])
    assert sent[0][0] == f"[Stoa] Retraining triggered {words}"


def test_commit_text_is_escaped(sent):
    cn.main(
        [
            "retrain-triggered", "--event", "push", "--commit", "abc1234",
            "--message", "<script>alert(1)</script> fix",
        ]
    )  # fmt: skip
    body = sent[0][1]
    assert "<script>" not in body and "&lt;script&gt;" in body


def test_smtp_settings_come_from_the_ci_secrets(monkeypatch):
    monkeypatch.delenv("AIRFLOW_CONN_SMTP_DEFAULT", raising=False)
    monkeypatch.setenv("STOA_SMTP_USER", "team@gmail.com")
    monkeypatch.setenv("STOA_SMTP_PASSWORD", "app-password")
    cn.use_ci_smtp()
    conn = alerts.smtp_settings()
    assert conn["login"] == "team@gmail.com" and conn["host"] == "smtp.gmail.com"
    assert conn["password"] == "app-password"


def test_without_secrets_nothing_is_sent_and_it_passes(monkeypatch):
    for k in ("AIRFLOW_CONN_SMTP_DEFAULT", "STOA_SMTP_USER", "STOA_ALERT_EMAILS"):
        monkeypatch.delenv(k, raising=False)
    assert cn.main(["retrain-triggered", "--event", "schedule"]) == 0


def test_a_broken_release_json_still_sends(sent, tmp_path):
    bad = tmp_path / "release.json"
    bad.write_text("{not json")
    cn.main(
        ["deployed"]
        + deploy_args(str(bad), "rich-v4_portable-v3_t1", "rich-v3_portable-v3_t0")
    )
    assert sent[0][0].startswith("[Stoa] New model deployed")


def test_the_module_needs_only_the_standard_library():
    # GitHub Actions runs it without installing the project.
    import ast
    import sys
    from pathlib import Path

    for mod in ("ci_notify", "alerts"):
        tree = ast.parse(Path(f"src/pipeline/{mod}.py").read_text())
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0:
                names = [n.module]
            for name in names:
                top = name.split(".")[0]
                assert top in sys.stdlib_module_names or top in ("src", "__future__"), (
                    name
                )
