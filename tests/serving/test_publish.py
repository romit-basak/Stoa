"""Publishing a serving release (src/serving/publish.py) with a fake bucket and a fake
release, so these run in CI without MLflow, data or credentials."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.api import model as model_mod
from src.serving import publish as pub


class FakeBlob:
    def __init__(self, store: dict[str, bytes], name: str, log: list[str]) -> None:
        self.store, self.name, self.log = store, name, log

    def exists(self) -> bool:
        return self.name in self.store

    def download_as_text(self) -> str:
        return self.store[self.name].decode()

    def upload_from_string(self, data: str) -> None:
        self.store[self.name] = data.encode()
        self.log.append(self.name)

    def upload_from_filename(self, path: str, timeout: int = 0) -> None:
        self.store[self.name] = Path(path).read_bytes()
        self.log.append(self.name)


class FakeBucket:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.log: list[str] = []

    def blob(self, name: str) -> FakeBlob:
        return FakeBlob(self.store, name, self.log)


def fake_build(versions: dict[str, str], tables: str = "t0"):
    """A stand-in for build(): writes a release folder without MLflow."""

    def build(site: str, out: Path) -> dict:
        for v, n in versions.items():
            (out / v / "model").mkdir(parents=True)
            (out / v / "model" / "MLmodel").write_text("flavors: {}\n")
            (out / v / "model.json").write_text(json.dumps({"version": n}))
        name = "_".join(f"{v}-v{n}" for v, n in versions.items()) + f"_t{tables}"
        release = {"release": name, "site": site}
        (out / "release.json").write_text(json.dumps(release))
        return release

    return build


@pytest.fixture
def bucket():
    return FakeBucket()


def run(monkeypatch, bucket, versions, tables="t0"):
    monkeypatch.setattr(pub, "build", fake_build(versions, tables))
    monkeypatch.delenv("STOA_GITHUB_DISPATCH_TOKEN", raising=False)
    return pub.publish("melbourne", store=pub.Store("melbourne", bucket))


def test_first_publish_uploads_the_release_then_moves_current(monkeypatch, bucket):
    out = run(monkeypatch, bucket, {"rich": "3", "portable": "3"})
    name = "rich-v3_portable-v3_tt0"
    assert out == {"release": name, "published": True, "dispatched": False}
    root = f"serving/melbourne/releases/{name}"
    assert f"{root}/rich/model.json" in bucket.store
    assert f"{root}/portable/model/MLmodel" in bucket.store
    assert bucket.store["serving/melbourne/CURRENT"].decode().strip() == name
    # COMPLETE after every file, CURRENT after COMPLETE: a reader never sees half a release.
    assert bucket.log[-2:] == [f"{root}/COMPLETE", "serving/melbourne/CURRENT"]


def test_publishing_the_same_release_again_uploads_nothing(monkeypatch, bucket):
    run(monkeypatch, bucket, {"rich": "3", "portable": "3"})
    n = len(bucket.log)
    out = run(monkeypatch, bucket, {"rich": "3", "portable": "3"})
    assert out["published"] is False and len(bucket.log) == n


def test_a_new_champion_or_new_tables_is_a_new_release(monkeypatch, bucket):
    run(monkeypatch, bucket, {"rich": "3", "portable": "3"})
    run(monkeypatch, bucket, {"rich": "4", "portable": "3"})
    assert pub.Store("melbourne", bucket).current() == "rich-v4_portable-v3_tt0"
    run(monkeypatch, bucket, {"rich": "4", "portable": "3"}, tables="t1")
    assert pub.Store("melbourne", bucket).current() == "rich-v4_portable-v3_tt1"


def test_going_back_to_a_complete_release_only_moves_current(monkeypatch, bucket):
    run(monkeypatch, bucket, {"rich": "3", "portable": "3"})
    run(monkeypatch, bucket, {"rich": "4", "portable": "3"})
    n = len(bucket.log)
    # e.g. after a registry rollback
    run(monkeypatch, bucket, {"rich": "3", "portable": "3"})
    assert bucket.log[n:] == ["serving/melbourne/CURRENT"]


def test_dry_run_uploads_nothing(monkeypatch, bucket, tmp_path):
    monkeypatch.setattr(pub, "build", fake_build({"rich": "3", "portable": "3"}))
    monkeypatch.setattr(pub, "REPO_ROOT", tmp_path)
    out = pub.publish("melbourne", dry_run=True, store=pub.Store("melbourne", bucket))
    assert out["published"] is False and bucket.store == {}
    assert (Path(out["path"]) / "rich" / "model.json").exists()


def test_dispatch_needs_a_token(monkeypatch):
    monkeypatch.delenv("STOA_GITHUB_DISPATCH_TOKEN", raising=False)
    assert pub.dispatch("r", "melbourne") is False


def test_dispatch_failure_does_not_fail_the_publish(monkeypatch):
    import requests

    monkeypatch.setenv("STOA_GITHUB_DISPATCH_TOKEN", "x")

    def boom(*a, **k):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "post", boom)
    assert pub.dispatch("r", "melbourne") is False


def test_tables_hash_follows_the_contents(monkeypatch, tmp_path):
    monkeypatch.setattr(pub, "REPO_ROOT", tmp_path)
    (tmp_path / "a.parquet").write_bytes(b"one")
    first = pub.tables_hash([Path("a.parquet")])
    assert first == pub.tables_hash([Path("a.parquet")])
    (tmp_path / "a.parquet").write_bytes(b"two")
    assert pub.tables_hash([Path("a.parquet")]) != first


def test_missing_required_tables_stop_the_publish(monkeypatch, tmp_path):
    monkeypatch.setattr(pub, "REPO_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="osm_segment_features"):
        pub.table_paths("melbourne")


def test_a_published_folder_carries_its_registry_label(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model.json").write_text(
        json.dumps(
            {
                "name": "stoa-flow-rich",
                "version": "3",
                "run_id": "abc",
                "metrics": {"log_mae_cv": 0.88},
            }
        )
    )
    uri, name, version, metrics, run_id = model_mod.published(str(tmp_path))
    assert uri == str(tmp_path / "model")
    assert (name, version, run_id) == ("stoa-flow-rich", "3", "abc")
    assert metrics == {"log_mae_cv": 0.88}
    # A plain model folder (no model.json) still loads as given, through resolve().
    assert model_mod.published(str(tmp_path / "model")) is None


def test_no_bucket_credentials_skips_on_a_clone_outside_the_team(monkeypatch):
    from src.pipeline import dvc_push

    def missing():
        raise dvc_push.MissingCredentials("no key")

    monkeypatch.setattr(dvc_push, "check_credentials", missing)
    monkeypatch.delenv("STOA_REQUIRE_DVC_PUSH", raising=False)
    monkeypatch.setattr(pub, "publish", lambda *a, **k: pytest.fail("published"))
    assert pub.main([]) == 0
    monkeypatch.setenv("STOA_REQUIRE_DVC_PUSH", "1")  # a team machine: fail loudly
    with pytest.raises(dvc_push.MissingCredentials):
        pub.main([])


def test_dispatch_starts_the_deploy_workflow_with_the_release(monkeypatch):
    import requests

    calls = []

    class Ok:
        def raise_for_status(self):
            pass

    def post(url, headers, json, timeout):
        calls.append((url, headers, json))
        return Ok()

    monkeypatch.setenv("STOA_GITHUB_DISPATCH_TOKEN", "tok")
    monkeypatch.setattr(requests, "post", post)
    assert pub.dispatch("rich-v4_portable-v3_t0123abcd", "melbourne") is True
    url, headers, body = calls[0]
    # workflow_dispatch (Actions: read and write), not repository_dispatch (Contents: write).
    assert url.endswith("/actions/workflows/deploy-api.yml/dispatches")
    assert body == {
        "ref": "main",
        "inputs": {"release": "rich-v4_portable-v3_t0123abcd"},
    }
    assert headers["Authorization"] == "Bearer tok"
