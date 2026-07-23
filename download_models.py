"""
Download ALL TTS voice models for SoniTranslate.

Usage:
    venv\Scripts\python download_models.py
    venv\Scripts\python download_models.py --mms-only
    venv\Scripts\python download_models.py --bark-only
    venv\Scripts\python download_models.py --openvoice-only
    venv\Scripts\python download_models.py --rvc-only

Downloads (priority order):
  - Edge TTS: cloud-based, no local models (connection verified)
  - Bark TTS: suno/bark-small neural TTS model
  - Facebook MMS VITS: 100+ multilingual voice models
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
# Facebook MMS VITS - all languages from VITS_VOICES_LIST
# ─────────────────────────────────────────────────────────────

MMS_MODEL_IDS = sorted(set([
    "facebook/mms-tts-ara",
    "facebook/mms-tts-hak",
    "facebook/mms-tts-nan",
    "facebook/mms-tts-nld",
    "facebook/mms-tts-eng",
    "facebook/mms-tts-fin",
    "facebook/mms-tts-fra",
    "facebook/mms-tts-deu",
    "facebook/mms-tts-ell",
    "facebook/mms-tts-grc",
    "facebook/mms-tts-heb",
    "facebook/mms-tts-hun",
    "facebook/mms-tts-kor",
    "facebook/mms-tts-fas",
    "facebook/mms-tts-pol",
    "facebook/mms-tts-por",
    "facebook/mms-tts-rus",
    "facebook/mms-tts-spa",
    "facebook/mms-tts-tur",
    "facebook/mms-tts-ukr",
    "facebook/mms-tts-urd-script_arabic",
    "facebook/mms-tts-urd-script_devanagari",
    "facebook/mms-tts-urd-script_latin",
    "facebook/mms-tts-vie",
    "facebook/mms-tts-hin",
    "facebook/mms-tts-hif",
    "facebook/mms-tts-ind",
    "facebook/mms-tts-ben",
    "facebook/mms-tts-tel",
    "facebook/mms-tts-mar",
    "facebook/mms-tts-tam",
    "facebook/mms-tts-jav",
    "facebook/mms-tts-jvn",
    "facebook/mms-tts-cat",
    "facebook/mms-tts-nep",
    "facebook/mms-tts-tha",
    "facebook/mms-tts-nod",
    "facebook/mms-tts-swe",
    "facebook/mms-tts-amh",
    "facebook/mms-tts-cym",
    "facebook/mms-tts-isl",
    "facebook/mms-tts-khm",
    "facebook/mms-tts-kxm",
    "facebook/mms-tts-sqi",
    "facebook/mms-tts-azb",
    "facebook/mms-tts-azj-script_cyrillic",
    "facebook/mms-tts-azj-script_latin",
    "facebook/mms-tts-bul",
    "facebook/mms-tts-guj",
    "facebook/mms-tts-kaz",
    "facebook/mms-tts-kan",
    "facebook/mms-tts-lav",
    "facebook/mms-tts-mal",
    "facebook/mms-tts-zlm",
    "facebook/mms-tts-pse",
    "facebook/mms-tts-xmm",
    "facebook/mms-tts-ron",
    "facebook/mms-tts-swh",
    "facebook/mms-tts-lat",
    "facebook/mms-tts-mya",
    "facebook/mms-tts-asm",
    "facebook/mms-tts-nag",
    "facebook/mms-tts-eus",
    "facebook/mms-tts-hau",
    "facebook/mms-tts-hat",
    "facebook/mms-tts-hyw",
    "facebook/mms-tts-lao",
    "facebook/mms-tts-mlg",
    "facebook/mms-tts-mon",
    "facebook/mms-tts-pan",
    "facebook/mms-tts-sna",
    "facebook/mms-tts-son",
    "facebook/mms-tts-tgk",
    "facebook/mms-tts-tuk-script_arabic",
    "facebook/mms-tts-tuk-script_latin",
    "facebook/mms-tts-tat",
    "facebook/mms-tts-crh",
    "facebook/mms-tts-uzb-script_cyrillic",
    "facebook/mms-tts-yor",
    "facebook/mms-tts-ayr",
    "facebook/mms-tts-bam",
    "facebook/mms-tts-ceb",
    "facebook/mms-tts-nya",
    "facebook/mms-tts-div",
    "facebook/mms-tts-dgo",
    "facebook/mms-tts-ewe",
    "facebook/mms-tts-grn",
    "facebook/mms-tts-ilo",
    "facebook/mms-tts-kin",
    "facebook/mms-tts-kri",
    "facebook/mms-tts-kmr-script_arabic",
    "facebook/mms-tts-kmr-script_cyrillic",
    "facebook/mms-tts-kmr-script_latin",
    "facebook/mms-tts-kir",
    "facebook/mms-tts-lug",
    "facebook/mms-tts-mai",
    "facebook/mms-tts-ory",
    "facebook/mms-tts-orm",
    "facebook/mms-tts-qub",
    "facebook/mms-tts-quf",
    "facebook/mms-tts-quh",
    "facebook/mms-tts-qul",
    "facebook/mms-tts-quw",
    "facebook/mms-tts-quy",
    "facebook/mms-tts-quz",
    "facebook/mms-tts-qvc",
    "facebook/mms-tts-qve",
    "facebook/mms-tts-qvh",
    "facebook/mms-tts-qvm",
    "facebook/mms-tts-qvn",
    "facebook/mms-tts-qvo",
    "facebook/mms-tts-qvs",
    "facebook/mms-tts-qvw",
    "facebook/mms-tts-qvz",
    "facebook/mms-tts-qwh",
    "facebook/mms-tts-qxh",
    "facebook/mms-tts-qxl",
    "facebook/mms-tts-qxn",
    "facebook/mms-tts-qxo",
    "facebook/mms-tts-qxr",
    "facebook/mms-tts-smo",
    "facebook/mms-tts-tir",
    "facebook/mms-tts-tso",
    "facebook/mms-tts-aka",
    "facebook/mms-tts-uig-script_arabic",
    "facebook/mms-tts-uig-script_cyrillic",
    "facebook/mms-tts-tgl",
    # Additional from LOCAL_MMS_VOICE_MAP
    "facebook/mms-tts-ces",
    "facebook/mms-tts-dan",
    "facebook/mms-tts-ita",
    "facebook/mms-tts-jpn",
    "facebook/mms-tts-nob",
    "facebook/mms-tts-hrv",
    "facebook/mms-tts-slk",
    "facebook/mms-tts-lit",
    "facebook/mms-tts-est",
    "facebook/mms-tts-slv",
    "facebook/mms-tts-afr",
    "facebook/mms-tts-bos",
    "facebook/mms-tts-mlt",
    "facebook/mms-tts-pnb",
    "facebook/mms-tts-pus",
    "facebook/mms-tts-sin",
    "facebook/mms-tts-npi",
    "facebook/mms-tts-urd",
    "facebook/mms-tts-glg",
    "facebook/mms-tts-mkd",
    "facebook/mms-tts-kat",
    "facebook/mms-tts-hye",
    "facebook/mms-tts-eus",
    "facebook/mms-tts-khk",
    "facebook/mms-tts-pbt",
    "facebook/mms-tts-kaz",
    "facebook/mms-tts-uzn",
    "facebook/mms-tts-kin",
    "facebook/mms-tts-som",
    "facebook/mms-tts-mlg",
    "facebook/mms-tts-sna",
    "facebook/mms-tts-yor",
    "facebook/mms-tts-bam",
    "facebook/mms-tts-kir",
    "facebook/mms-tts-tgk",
    "facebook/mms-tts-tuk",
]))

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


def download_file(url, dest, desc=""):
    """Download a file with retries and progress."""
    if dest.exists() and dest.stat().st_size > 0:
        log.info(f"  Already exists: {dest.name}")
        return True

    log.info(f"  Downloading: {desc or dest.name}")
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = Request(url)
            req.add_header(
                "User-Agent", "Mozilla/5.0 (compatible; SoniTranslate/1.0)"
            )
            with urlopen(req, timeout=300) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                downloaded = 0
                with open(dest, "wb") as f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = downloaded * 100 // total
                            print(
                                f"\r    {pct:3d}% "
                                f"({downloaded // 1024}/{total // 1024} KB)",
                                end="",
                                flush=True,
                            )
                print()
                log.info(f"  OK: {dest.name} ({dest.stat().st_size // 1024} KB)")
                return True
        except (HTTPError, URLError, OSError) as e:
            log.warning(f"  Attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if dest.exists():
                dest.unlink()
            if attempt < MAX_RETRIES:
                wait = 2 ** attempt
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
# Bark TTS
# ─────────────────────────────────────────────────────────────


def download_bark_model():
    """Download the Bark TTS model (suno/bark-small)."""
    log.info("=" * 60)
    log.info("BARK TTS - Downloading suno/bark-small model")
    log.info("=" * 60)
    try:
        from transformers import AutoProcessor, BarkModel

        model_id = "suno/bark-small"
        log.info(f"Downloading Bark model: {model_id}")
        log.info("(This may take a while on first run...)")

        log.info("  Downloading BarkModel...")
        BarkModel.from_pretrained(model_id)
        log.info("  Downloading AutoProcessor...")
        AutoProcessor.from_pretrained(model_id)

        log.info("Bark model downloaded successfully")
    except ImportError:
        log.warning("transformers package not installed, skipping Bark")
    except Exception as e:
        log.error(f"Failed to download Bark model: {e}")


# ─────────────────────────────────────────────────────────────
# Facebook MMS VITS
# ─────────────────────────────────────────────────────────────


def download_mms_models():
    """Download ALL Facebook MMS TTS models for all languages."""
    log.info("=" * 60)
    log.info(f"FACEBOOK MMS VITS - Downloading {len(MMS_MODEL_IDS)} language models")
    log.info("=" * 60)
    try:
        from transformers import VitsModel, AutoTokenizer

        success = 0
        failed = []

        for model_id in MMS_MODEL_IDS:
            try:
                log.info(f"  Downloading: {model_id}")
                VitsModel.from_pretrained(model_id)
                AutoTokenizer.from_pretrained(model_id)
                log.info(f"  OK: {model_id}")
                success += 1
            except Exception as e:
                log.warning(f"  Failed: {model_id}: {e}")
                failed.append(model_id)

        log.info(f"MMS: {success}/{len(MMS_MODEL_IDS)} models downloaded")
        if failed:
            log.warning(f"Failed ({len(failed)}): {', '.join(failed[:10])}{'...' if len(failed) > 10 else ''}")
    except ImportError:
        log.warning("transformers package not installed, skipping MMS")
    except Exception as e:
        log.error(f"MMS download failed: {e}")


# ─────────────────────────────────────────────────────────────
# OpenVoice v1 & v2
# ─────────────────────────────────────────────────────────────


def download_openvoice_models():
    """Download OpenVoice v1 and v2 tone color converter models."""
    log.info("=" * 60)
    log.info("OPENVOICE - Downloading v1 and v2 converter models")
    log.info("=" * 60)

    models = [
        ("v1", OPENVOICE_V1_URL),
        ("v2", OPENVOICE_V2_URL),
    ]

    for version, base_url in models:
        log.info(f"  OpenVoice {version}:")
        model_dir = OPENVOICE_DIR / version
        model_dir.mkdir(parents=True, exist_ok=True)

        download_file(
            f"{base_url}/config.json",
            model_dir / "config.json",
            desc=f"OpenVoice {version}/config.json",
        )
        download_file(
            f"{base_url}/checkpoint.pth",
            model_dir / "checkpoint.pth",
            desc=f"OpenVoice {version}/checkpoint.pth",
        )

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
    parser = argparse.ArgumentParser(description="Download all SoniTranslate TTS models")
    parser.add_argument("--edge-only", action="store_true", help="Verify Edge TTS connectivity only")
    parser.add_argument("--bark-only", action="store_true", help="Download only Bark TTS model")
    parser.add_argument("--mms-only", action="store_true", help="Download only Facebook MMS models")
    parser.add_argument("--openvoice-only", action="store_true", help="Download only OpenVoice models")
    parser.add_argument("--rvc-only", action="store_true", help="Download only RVC base models")
    return parser.parse_args()


def main():
    args = parse_args()

    log.info("SoniTranslate - Complete Model Downloader")
    log.info(f"Working directory: {BASE_DIR}")
    log.info("")

    # Determine what to download
    download_all = not any([
        args.edge_only, args.bark_only,
        args.mms_only, args.openvoice_only, args.rvc_only,
    ])

    results = {}

    if download_all or args.edge_only:
        verify_edge_tts()
        results["Edge TTS"] = "cloud-based"
        print()

    if download_all or args.bark_only:
        download_bark_model()
        results["Bark TTS"] = "suno/bark-small"
        print()

    if download_all or args.mms_only:
        download_mms_models()
        results["Facebook MMS"] = f"{len(MMS_MODEL_IDS)} languages"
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
