import hashlib
import logging
import os
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


def default_cache_dir():
    return Path(
        os.environ.get(
            "HUMDEX_AUDIO_CACHE_DIR",
            Path(tempfile.gettempdir()) / "humdex-audio-cache",
        )
    )


def transcode_audio(
    source_path, target_path, track_label=None, bitrate="128k", max_seconds=None
):
    source = Path(source_path)
    target = Path(target_path)
    label = track_label or source.stem

    if not source.exists():
        logger.warning("Audio unavailable for %s: missing source %s", label, source)
        return None

    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp.mp3")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-map_metadata",
        "-1",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        *(["-t", str(max_seconds)] if max_seconds else []),
        "-f",
        "mp3",
        str(temp),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        temp.unlink(missing_ok=True)
        logger.warning("Audio unavailable for %s: ffmpeg failed: %s", label, exc)
        return None

    if (
        completed.returncode != 0
        or not temp.exists()
        or temp.stat().st_size == 0
    ):
        temp.unlink(missing_ok=True)
        lines = (completed.stderr or "").strip().splitlines()
        detail = lines[-1] if lines else f"exit status {completed.returncode}"
        logger.warning("Audio unavailable for %s: %s", label, detail)
        return None

    temp.replace(target)
    return target


def preview_audio(source_path, track_label=None, cache_dir=None):
    source = Path(source_path).resolve()
    root = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    digest = hashlib.sha1(str(source).encode()).hexdigest()[:10]
    target = root / f"{source.stem}_{digest}.mp3"
    if target.exists() and target.stat().st_size > 0:
        return target
    return transcode_audio(source, target, track_label=track_label)
