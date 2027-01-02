"""Check PyPI for newer releases and install updates or optional extras via `uv pip`."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from phoneme_toolkit import acoustic_ipa
from phoneme_toolkit.backends.openai_whisper import is_openai_whisper_available

logger = logging.getLogger(__name__)

PACKAGE_NAME = "phoneme-toolkit"
PYPI_JSON_URL = "https://pypi.org/pypi/phoneme-toolkit/json"
PYPI_PROJECT_URL = "https://pypi.org/project/phoneme-toolkit/"
MAX_PYPI_RESPONSE_BYTES = 1024 * 1024
MAX_VERSION_LENGTH = 64
_RELEASE_VERSION_RE = re.compile(r"^v?(\d+(?:\.\d+)*)")
_INSTALL_LOCK = threading.Lock()
ExtraId = Literal["acoustic", "openai-whisper"]


class InstallInProgressError(RuntimeError):
    """Raised when a package install or upgrade is requested while another is active."""


@dataclass(frozen=True, slots=True)
class ExtraSpec:
    """Allowlisted optional package extra shown in the Settings dialog."""

    extra_id: ExtraId
    label: str
    description: str
    download_size: str
    is_available: Callable[[], bool]


EXTRAS_CATALOG: tuple[ExtraSpec, ...] = (
    ExtraSpec(
        extra_id="acoustic",
        label="Acoustic IPA & Forced Alignment (Wav2Vec2)",
        description="Enable Acoustic IPA with Wav2Vec2 and forced CTC word alignment",
        download_size="~2 GB download including PyTorch and model weights",
        is_available=acoustic_ipa.is_acoustic_available,
    ),
    ExtraSpec(
        extra_id="openai-whisper",
        label="OpenAI Whisper backend",
        description="Enable the optional openai-whisper transcription backend",
        download_size="~500 MB download plus Whisper model weights",
        is_available=is_openai_whisper_available,
    ),
)

_ALLOWED_EXTRAS: dict[str, ExtraSpec] = {spec.extra_id: spec for spec in EXTRAS_CATALOG}


@dataclass(frozen=True, slots=True)
class UpdateCheckResult:
    """Result returned by querying PyPI for the latest release version."""

    current_version: str
    latest_version: str
    update_available: bool
    release_url: str


@dataclass(frozen=True, slots=True)
class InstallResult:
    """Outcome of invoking `uv pip install` for an upgrade or optional extras."""

    ok: bool
    command: tuple[str, ...]
    message: str
    output: str
    restart_required: bool


def parse_version_tuple(version: str) -> tuple[int, ...] | None:
    """Parse the numeric release prefix of a version string (e.g. `1.2.3` -> `(1, 2, 3)`)."""
    match = _RELEASE_VERSION_RE.match(version.strip())
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def is_newer_version(latest: str, current: str) -> bool:
    """Return True when `latest` has a strictly higher numeric release version than `current`."""
    latest_parts = parse_version_tuple(latest)
    current_parts = parse_version_tuple(current)
    if latest_parts is None or current_parts is None:
        return False
    width = max(len(latest_parts), len(current_parts))
    padded_latest = (*latest_parts, *([0] * (width - len(latest_parts))))
    padded_current = (*current_parts, *([0] * (width - len(current_parts))))
    return padded_latest > padded_current


def check_for_updates(current_version: str, *, timeout_s: float = 5.0) -> UpdateCheckResult:
    """Query the PyPI JSON API and compare the latest release with `current_version`."""
    req = urllib.request.Request(
        PYPI_JSON_URL,
        headers={"Accept": "application/json", "User-Agent": f"{PACKAGE_NAME}/{current_version}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 -- fixed PyPI HTTPS endpoint
            raw_bytes = resp.read(MAX_PYPI_RESPONSE_BYTES + 1)
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as err:
        logger.warning("Failed to fetch PyPI update metadata: %r", err)
        raise RuntimeError("Could not check PyPI for updates.") from err
    if len(raw_bytes) > MAX_PYPI_RESPONSE_BYTES:
        raise RuntimeError("PyPI response exceeded maximum allowed size.")
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as err:
        logger.warning("Failed to parse PyPI update metadata: %r", err)
        raise RuntimeError("PyPI returned an invalid update payload.") from err
    info = payload.get("info") if isinstance(payload, dict) else None
    raw_version = info.get("version") if isinstance(info, dict) else None
    latest = raw_version.strip() if isinstance(raw_version, str) else ""
    if not latest:
        raise RuntimeError("PyPI response did not include a package version.")
    if len(latest) > MAX_VERSION_LENGTH:
        raise RuntimeError("PyPI returned an invalid package version.")
    return UpdateCheckResult(
        current_version=current_version,
        latest_version=latest,
        update_available=is_newer_version(latest, current_version),
        release_url=PYPI_PROJECT_URL,
    )


def validate_extras(extras: Sequence[str]) -> tuple[ExtraId, ...]:
    """Return deduplicated, sorted allowlisted extras or raise ValueError for unknown names."""
    valid: set[ExtraId] = set()
    for name in extras:
        spec = _ALLOWED_EXTRAS.get(name)
        if spec is None:
            raise ValueError(f"Unsupported extra: {name!r}.")
        valid.add(spec.extra_id)
    return tuple(sorted(valid))


def build_install_command(
    extras: Sequence[str] = (),
    *,
    upgrade: bool = False,
    python_executable: str | None = None,
) -> list[str]:
    """Construct the fixed `uv pip install` argv targeting the active Python environment."""
    if not upgrade and not extras:
        raise ValueError("Specify upgrade=True or at least one optional extra to install.")
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise RuntimeError("uv was not found on PATH. Install uv before updating from Settings.")
    checked_extras = validate_extras(extras)
    target = f"{PACKAGE_NAME}[{','.join(checked_extras)}]" if checked_extras else PACKAGE_NAME
    cmd = [uv_bin, "pip", "install", "--python", python_executable or sys.executable]
    if upgrade:
        cmd.append("--upgrade")
    cmd.append(target)
    return cmd


def install_packages(
    *,
    upgrade: bool = False,
    extras: Sequence[str] = (),
    timeout_s: float = 600.0,
) -> InstallResult:
    """Install a package upgrade and/or allowlisted extras via `uv pip` under a lock."""
    cmd = build_install_command(extras, upgrade=upgrade)
    if not _INSTALL_LOCK.acquire(blocking=False):
        raise InstallInProgressError("Another package installation is already running.")
    try:
        logger.info("Running package update command: %s", " ".join(cmd))
        proc = subprocess.run(  # noqa: S603 -- fixed allowlisted uv pip argv, no shell
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        logger.warning("Package installation command failed: %r", err)
        raise RuntimeError("Package installation failed.") from err
    finally:
        _INSTALL_LOCK.release()
    combined = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
    if proc.returncode != 0:
        return InstallResult(
            ok=False,
            command=tuple(cmd),
            message=f"uv pip install exited with code {proc.returncode}.",
            output=combined[-4000:],
            restart_required=False,
        )
    return InstallResult(
        ok=True,
        command=tuple(cmd),
        message="Installation complete. Close and reopen Phoneme Toolkit to apply the changes.",
        output=combined[-4000:],
        restart_required=True,
    )
