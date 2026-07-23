import os
import copy
import hashlib
from tqdm import tqdm
from .logging_setup import logger

NLLB_MODEL_OPTIONS = {
    "NLLB-200-Distilled-600M": "facebook/nllb-200-distilled-600M",
    "NLLB-200-1.3B": "facebook/nllb-200-1.3B",
    "NLLB-200-3.3B": "facebook/nllb-200-3.3B",
}

NLLB_MODEL_DIR = os.path.join("downloads", "nllb_ctranslate2")

LANG_TO_NLLB = {
    "ar": "arb_Arab",
    "zh": "zho_Hans",
    "zh-CN": "zho_Hans",
    "zh-TW": "zho_Hant",
    "cs": "ces_Latn",
    "da": "dan_Latn",
    "nl": "nld_Latn",
    "en": "eng_Latn",
    "fi": "fin_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "el": "ell_Grek",
    "he": "heb_Hebr",
    "hu": "hun_Latn",
    "it": "ita_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "fa": "pes_Arab",
    "pl": "pol_Latn",
    "pt": "por_Latn",
    "ru": "rus_Cyrl",
    "es": "spa_Latn",
    "tr": "tur_Latn",
    "uk": "ukr_Cyrl",
    "ur": "urd_Arab",
    "vi": "vie_Latn",
    "hi": "hin_Deva",
    "id": "ind_Latn",
    "bn": "ben_Beng",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "ta": "tam_Taml",
    "jw": "jav_Latn",
    "jv": "jav_Latn",
    "ca": "cat_Latn",
    "ne": "npi_Deva",
    "th": "tha_Thai",
    "sv": "swe_Latn",
    "am": "amh_Ethi",
    "cy": "cym_Latn",
    "et": "est_Latn",
    "hr": "hrv_Latn",
    "is": "isl_Latn",
    "ka": "kat_Geor",
    "km": "khm_Khmr",
    "sk": "slk_Latn",
    "sq": "sqi_Latn",
    "sr": "srp_Cyrl",
    "az": "azj_Latn",
    "bg": "bul_Cyrl",
    "gl": "glg_Latn",
    "gu": "guj_Gujr",
    "kk": "kaz_Cyrl",
    "kn": "kan_Knda",
    "lt": "lit_Latn",
    "lv": "lav_Latn",
    "mk": "mkd_Cyrl",
    "ml": "mal_Mlym",
    "ms": "zsm_Latn",
    "ro": "ron_Latn",
    "si": "sin_Sinh",
    "su": "sun_Latn",
    "sw": "swh_Latn",
    "af": "afr_Latn",
    "bs": "bos_Latn",
    "la": "lat_Latn",
    "my": "mya_Mymr",
    "no": "nob_Latn",
    "nb": "nob_Latn",
    "as": "asm_Beng",
    "eu": "eus_Latn",
    "ha": "hau_Latn",
    "ht": "hat_Latn",
    "hy": "hye_Armn",
    "lo": "lao_Laoo",
    "mg": "mlg_Latn",
    "mn": "khk_Cyrl",
    "mt": "mlt_Latn",
    "pa": "pan_Guru",
    "ps": "pbt_Arab",
    "sl": "slv_Latn",
    "sn": "sna_Latn",
    "so": "som_Latn",
    "tg": "tgk_Cyrl",
    "tk": "tuk_Latn",
    "tt": "tat_Cyrl",
    "uz": "uzn_Latn",
    "yo": "ybo_Latn",
    "tl": "tgl_Latn",
    "ay": "ayr_Latn",
    "bm": "bam_Latn",
    "ceb": "ceb_Latn",
    "ny": "nya_Latn",
    "dv": "div_Thaa",
    "doi": "dgo_Deva",
    "ee": "ewe_Latn",
    "gn": "grn_Latn",
    "ilo": "ilo_Latn",
    "rw": "kin_Latn",
    "kri": "kri_Latn",
    "ku": "kmr_Latn",
    "ky": "kir_Cyrl",
    "lg": "lug_Latn",
    "mai": "mai_Deva",
    "or": "ory_Deva",
    "om": "gaz_Latn",
    "qu": "quc_Latn",
    "sm": "smo_Latn",
    "ti": "tig_Ethi",
    "ts": "tso_Latn",
    "ak": "aka_Latn",
    "ug": "uig_Arab",
}

_nllb_models = {}


def get_nllb_lang_code(lang_code):
    if not lang_code or lang_code == "auto":
        return None
    code = lang_code.split("|")[0].strip().lower()
    nllb_code = LANG_TO_NLLB.get(code)
    if not nllb_code:
        logger.warning(
            f"Language code '{code}' not found in NLLB mapping. "
            "Using eng_Latn as fallback."
        )
        return "eng_Latn"
    return nllb_code


def _model_cache_path(model_name):
    model_id = NLLB_MODEL_OPTIONS.get(model_name, model_name)
    short_hash = hashlib.md5(model_id.encode()).hexdigest()[:8]
    safe_name = model_id.replace("/", "_")
    return os.path.join(NLLB_MODEL_DIR, f"{safe_name}_{short_hash}")


def _convert_and_cache_model(model_name):
    from huggingface_hub import snapshot_download

    model_id = NLLB_MODEL_OPTIONS.get(model_name, model_name)
    cache_path = _model_cache_path(model_name)

    if os.path.exists(cache_path) and os.listdir(cache_path):
        logger.info(f"Loading cached NLLB model from: {cache_path}")
        import ctranslate2
        return ctranslate2.Translator(cache_path, device="auto")

    logger.info(f"Downloading and converting NLLB model: {model_id}")
    logger.info("This may take a while on first run...")

    import time as _time
    max_retries = 5
    downloaded_dir = None
    for attempt in range(max_retries):
        try:
            downloaded_dir = snapshot_download(
                model_id,
                allow_patterns=[
                    "*.json", "*.txt", "*.model", "*.bin",
                    "*.py", "*.pt",
                ],
            )
            break
        except Exception as download_error:
            wait_time = 2 ** attempt * 5
            logger.warning(
                f"Download attempt {attempt + 1}/{max_retries} failed: "
                f"{download_error}"
            )
            if attempt < max_retries - 1:
                logger.info(f"Retrying in {wait_time} seconds...")
                _time.sleep(wait_time)
            else:
                raise FileNotFoundError(
                    f"Failed to download NLLB model '{model_id}' after "
                    f"{max_retries} attempts. HuggingFace may be "
                    "temporarily unavailable. Please try again later."
                ) from download_error

    import glob as _glob
    bin_files = _glob.glob(os.path.join(downloaded_dir, "*.bin"))
    if not bin_files:
        raise FileNotFoundError(
            f"No .bin weight files found in {downloaded_dir}. "
            "Model download may have failed. "
            "Try deleting the HuggingFace cache and retrying."
        )
    logger.info(f"Found {len(bin_files)} .bin weight files")

    try:
        import ctranslate2

        os.makedirs(NLLB_MODEL_DIR, exist_ok=True)
        ctranslate2.converters.TransformersConverter(
            downloaded_dir
        ).convert(cache_path)
        logger.info(f"Model converted and cached to: {cache_path}")
        return ctranslate2.Translator(cache_path, device="auto")
    except Exception as error:
        logger.error(f"CTranslate2 conversion failed: {error}")
        raise


def get_nllb_translator(model_name="NLLB-200-Distilled-600M"):
    if model_name in _nllb_models:
        return _nllb_models[model_name]

    translator = _convert_and_cache_model(model_name)
    _nllb_models[model_name] = translator
    return translator


def nllb_translate_iterative(
    segments, target, source=None, model_name="NLLB-200-Distilled-600M"
):
    segments_ = copy.deepcopy(segments)
    translator = get_nllb_translator(model_name)

    src_lang = get_nllb_lang_code(source)
    tgt_lang = get_nllb_lang_code(target)

    if not src_lang:
        src_lang = "eng_Latn"

    progress_bar = tqdm(total=len(segments_), desc="Translating (NLLB)")

    for i, seg in enumerate(segments_):
        text = seg["text"].strip()
        if not text:
            progress_bar.update(1)
            continue

        try:
            results = translator.translate_batch(
                [text],
                source_lang=src_lang,
                target_lang=tgt_lang,
            )
            translated = results[0][0].target_text
            segments_[i]["text"] = translated.strip()
        except Exception as error:
            logger.error(
                f"NLLB translation failed for segment {i}: {error}. "
                "Keeping original text."
            )

        progress_bar.update(1)

    progress_bar.close()
    return segments_


def nllb_translate_batch(
    segments, target, source=None, model_name="NLLB-200-Distilled-600M"
):
    segments_ = copy.deepcopy(segments)
    translator = get_nllb_translator(model_name)

    src_lang = get_nllb_lang_code(source)
    tgt_lang = get_nllb_lang_code(target)

    if not src_lang:
        src_lang = "eng_Latn"

    texts = [seg["text"].strip() for seg in segments_]

    batch_size = 32
    progress_bar = tqdm(total=len(texts), desc="Translating (NLLB)")

    translated_texts = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_clean = [t if t else " " for t in batch]

        try:
            results = translator.translate_batch(
                batch_clean,
                source_lang=src_lang,
                target_lang=tgt_lang,
            )
            for result in results:
                translated_texts.append(result[0].target_text.strip())
        except Exception as error:
            logger.error(
                f"NLLB batch translation failed: {error}. "
                "Falling back to iterative."
            )
            progress_bar.close()
            return nllb_translate_iterative(
                segments, target, source, model_name
            )

        progress_bar.update(len(batch))

    progress_bar.close()

    if len(translated_texts) != len(segments_):
        logger.error(
            f"NLLB output length mismatch: {len(translated_texts)} "
            f"vs {len(segments_)}. Falling back to iterative."
        )
        return nllb_translate_iterative(
            segments, target, source, model_name
        )

    for i, translated_text in enumerate(translated_texts):
        segments_[i]["text"] = translated_text

    return segments_
