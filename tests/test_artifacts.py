import hashlib

import pytest

from purchase_intent import artifacts
from purchase_intent.artifacts import ArtifactError, ensure_artifact
from purchase_intent.features import FEATURE_COLUMNS

GOOD = b"trusted model bytes"
GOOD_SHA = hashlib.sha256(GOOD).hexdigest()


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(artifacts.time, "sleep", lambda seconds: None)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.pkl"
    path.write_bytes(GOOD)
    return path


@pytest.fixture
def target(tmp_path):
    return tmp_path / "cache" / "model.pkl"


def test_published_model_has_the_expected_interface(model):
    assert list(model.feature_names_in_) == FEATURE_COLUMNS
    assert list(model.classes_) == [0, 1]


def test_downloads_and_verifies(source, target):
    assert ensure_artifact(source.as_uri(), target, GOOD_SHA).read_bytes() == GOOD


def test_verified_copy_is_reused_without_network(target):
    target.parent.mkdir()
    target.write_bytes(GOOD)
    assert ensure_artifact("file:///does/not/exist", target, GOOD_SHA) == target


def test_corrupted_copy_is_replaced(source, target):
    target.parent.mkdir()
    target.write_bytes(b"truncated")
    assert ensure_artifact(source.as_uri(), target, GOOD_SHA).read_bytes() == GOOD


def test_tampered_download_is_rejected_and_not_kept(source, target):
    source.write_bytes(b"tampered")
    with pytest.raises(ArtifactError):
        ensure_artifact(source.as_uri(), target, GOOD_SHA)
    assert list(target.parent.iterdir()) == []


def test_failed_download_is_retried(target, monkeypatch):
    calls = []

    def offline(url, timeout):
        calls.append(url)
        raise OSError("network down")

    monkeypatch.setattr(artifacts.urllib.request, "urlopen", offline)
    with pytest.raises(ArtifactError):
        ensure_artifact("https://example.invalid/model.pkl", target, GOOD_SHA, attempts=3)
    assert len(calls) == 3


def test_tampered_model_is_never_deserialized(source, target, monkeypatch):
    source.write_bytes(b"tampered")
    monkeypatch.setattr(
        artifacts, "ensure_artifact",
        lambda: ensure_artifact(source.as_uri(), target, GOOD_SHA),
    )
    monkeypatch.setattr(
        artifacts.joblib, "load", lambda path: pytest.fail("loaded an unverified file")
    )
    with pytest.raises(ArtifactError):
        artifacts.load_model()
