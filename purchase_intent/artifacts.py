"""Download, verify and load the trained model.

The model is a pickle, so loading an untrusted copy could run arbitrary code.
Nothing is deserialized until its SHA-256 matches the pinned value.
"""

import hashlib
import logging
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import joblib

from purchase_intent.features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

MODEL_URL = (
    "https://github.com/Harshitha724/Online-shopping-intent-predictor"
    "/releases/download/v1.0/final_model.pkl"
)
MODEL_SHA256 = "71a2d83a4a73c6fe8f0c865aa028d12ea3a14f10b0164ca4dd05d9245cce64f9"
MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "final_model.pkl"

_CHUNK = 1024 * 1024


class ArtifactError(RuntimeError):
    """The model could not be obtained, verified or loaded."""


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified(url, path, sha256, timeout):
    """Download to a temporary file and move it into place only once verified."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".part")
    partial = Path(name)
    try:
        with (
            os.fdopen(handle, "wb") as out,
            urllib.request.urlopen(url, timeout=timeout) as response,
        ):
            while chunk := response.read(_CHUNK):
                out.write(chunk)
        if sha256_of(partial) != sha256:
            raise ArtifactError(f"Checksum mismatch for {url}")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def ensure_artifact(
    url=MODEL_URL, path=MODEL_PATH, sha256=MODEL_SHA256, attempts=3, timeout=30
):
    """Return the path of a verified artifact, downloading it when needed."""
    path = Path(path)
    if path.exists():
        if sha256_of(path) == sha256:
            return path
        logger.warning("Cached %s failed its checksum, downloading again", path.name)

    for attempt in range(1, attempts + 1):
        try:
            _download_verified(url, path, sha256, timeout)
            return path
        except (OSError, ArtifactError) as error:
            logger.warning("Download attempt %d/%d failed: %s", attempt, attempts, error)
            if attempt == attempts:
                raise ArtifactError(f"Could not obtain {path.name}") from error
            time.sleep(2 ** (attempt - 1))


def load_model():
    """Load the verified model and check it has the interface the app expects."""
    path = ensure_artifact()
    try:
        model = joblib.load(path)
    except Exception as error:
        raise ArtifactError("The model file could not be deserialized") from error

    if list(model.feature_names_in_) != FEATURE_COLUMNS:
        raise ArtifactError("The model expects different features from the app")
    if list(model.classes_) != [0, 1]:
        raise ArtifactError(f"Unexpected model classes: {list(model.classes_)}")
    return model
