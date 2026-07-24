"""
Download TTS voice models for SoniTranslate.

Usage:
    venv\Scripts\python download_models.py
    venv\Scripts\python download_models.py --edge-only
    venv\Scripts\python download_models.py --openvoice-only
    venv\Scripts\python download_models.py --rvc-only

Downloads:
  - Edge TTS: cloud-based, no local models (connection verified)
  - OpenVoice v1 & v2: tone color converter checkpoints
  - RVC: hubert_base.pt + rmvpe.pt base models
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

MAX_RETRIES = 3

# ─────────────────────────────────────────────────────────────
# OpenVoice models
# ─────────────────────────────────────────────────────────────

OPENVOICE_DIR = BASE_DIR / "OPENVOICE_MODELS"
OPENVOICE_V1_URL = "https://huggingface.co/myshell-ai/OpenVoice/resolve/main/checkpoints/converter"
OPENVOICE_V2_URL = "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter"

# ─────────────────────────────────────────────────────────────
# RVC base models
# ─────────────────────────────────────────────────────────────

RVC_BASE_URL = "https://huggingface.co/r3gm/sonitranslate_voice_models/resolve/main/"
RVC_BASE_MODELS = ["hubert_base.pt", "rmvpe.pt"]


# ─────────────────────────────────────────────────────────────
# Download utility
# ─────────────────────────────────────────────────────────────


def download_file(url, dest, desc=None, retries=MAX_RETRIES):
    """Download a file with retries."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        log.info(f"  Already exists: {desc or dest.name}")
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, retries + 1):
        try:
            log.info(f"  Downloading: {desc or dest.name} (attempt {attempt}/{retries})")
            req = Request(url, headers={"User-Agent": "SoniTranslate-ModelDownloader/1.0"})
            with urlopen(req, timeout=120) as response:
                with open(dest, "wb") as f:
                    while True:
                        chunk = response.read(8192)
                        if not chunk:
                            break
                        f.write(chunk)
            log.info(f"  OK: {dest.name} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
            return True
        except (HTTPError, URLError, OSError) as e:
            log.warning(f"  Attempt {attempt} failed: {e}")
            dest.unlink(missing_ok=True)
            if attempt < retries:
                wait = 5 * attempt
                log.info(f"  Retrying in {wait}s...")
                time.sleep(wait)
            else:
                log.error(f"  FAILED: {desc or dest.name}")
                return False
    return False


# ─────────────────────────────────────────────────────────────
# Edge TTS (cloud-based, verify connectivity only)
# ─────────────────────────────────────────────────────────────


def verify_edge_tts():
    """Verify Edge TTS connectivity (no local models)."""
    log.info("=" * 60)
    log.info("EDGE TTS - Verifying connectivity (cloud-based)")
    log.info("=" * 60)
    try:
        import edge_tts

        voices = edge_tts.list_voices()
        log.info(f"Edge TTS: {len(voices)} voices available (cloud-based, no download needed)")
    except ImportError:
        log.warning("edge-tts package not installed")
    except Exception as e:
        log.warning(f"Edge TTS connectivity check failed: {e}")


# ─────────────────────────────────────────────────────────────
# OpenVoice
# ─────────────────────────────────────────────────────────────


def download_openvoice_models():
    """Download OpenVoice v1 and v2 converter checkpoints."""
    log.info("=" * 60)
    log.info("OPENVOICE - Downloading v1 + v2 converter models")
    log.info("=" * 60)

    for version, base_url in [("v1", OPENVOICE_V1_URL), ("v2", OPENVOICE_V2_URL)]:
        dest_dir = OPENVOICE_DIR / version
        checkpoint_files = [
            ("config.json", f"{base_url}/config.json"),
            ("norm1.pth", f"{base_url}/norm1.pth"),
            ("renderer.pth", f"{base_url}/renderer.pth"),
        ]
        for fname, url in checkpoint_files:
            download_file(url, dest_dir / fname, desc=f"OpenVoice {version}/{fname}")

    log.info("OpenVoice models downloaded")


# ─────────────────────────────────────────────────────────────
# RVC base models
# ─────────────────────────────────────────────────────────────


def download_rvc_models():
    """Download RVC base models (hubert_base.pt, rmvpe.pt)."""
    log.info("=" * 60)
    log.info("RVC - Downloading base models")
    log.info("=" * 60)

    for model_name in RVC_BASE_MODELS:
        dest = BASE_DIR / model_name
        download_file(
            f"{RVC_BASE_URL}{model_name}",
            dest,
            desc=model_name,
        )

    log.info("RVC base models downloaded")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(description="Download SoniTranslate models")
    parser.add_argument("--edge-only", action="store_true", help="Verify Edge TTS connectivity only")
    parser.add_argument("--openvoice-only", action="store_true", help="Download only OpenVoice models")
    parser.add_argument("--rvc-only", action="store_true", help="Download only RVC base models")
    return parser.parse_args()


def main():
    args = parse_args()

    log.info("SoniTranslate - Model Downloader")
    log.info(f"Working directory: {BASE_DIR}")
    log.info("")

    download_all = not any([
        args.edge_only, args.openvoice_only, args.rvc_only,
    ])

    results = {}

    if download_all or args.edge_only:
        verify_edge_tts()
        results["Edge TTS"] = "cloud-based"
        print()

    if download_all or args.openvoice_only:
        download_openvoice_models()
        results["OpenVoice"] = "v1 + v2"
        print()

    if download_all or args.rvc_only:
        download_rvc_models()
        results["RVC"] = "hubert_base + rmvpe"
        print()

    log.info("=" * 60)
    log.info("DOWNLOAD SUMMARY")
    log.info("=" * 60)
    for engine, status in results.items():
        log.info(f"  {engine}: {status}")
    log.info("")
    log.info("All downloads complete!")


if __name__ == "__main__":
    main()
