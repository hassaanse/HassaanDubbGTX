from gtts import gTTS
import edge_tts, asyncio, json, glob # noqa
from tqdm import tqdm
import librosa, os, re, torch, gc, time, random # noqa
from .language_configuration import fix_code_language
from .utils import (
    download_manager,
    create_directories,
    copy_files,
    rename_file,
    remove_directory_contents,
    remove_files,
    run_command,
    write_chunked,
)
import numpy as np
from typing import Any, Dict
from pathlib import Path
import soundfile as sf
import platform
import logging
from .logging_setup import logger

_DEFAULT_EDGE_VOICE = {"en-US-GuyNeural-Male"}


def verify_saved_file_and_size(filename):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File '{filename}' was not saved.")
    if os.path.getsize(filename) == 0:
        raise ValueError(
            f"File '{filename}' has a zero size. "
            "Related to incorrect TTS for the target language"
        )


def error_handling_in_tts(error, segment, TRANSLATE_AUDIO_TO, filename):
    logger.error(f"Error: {str(error)}")
    try:
        lang_code = fix_code_language(TRANSLATE_AUDIO_TO)
        tts = gTTS(segment["text"], lang=lang_code)
        temp_mp3 = filename[:-3] + "mp3"
        tts.save(temp_mp3)
        data, sample_rate = sf.read(temp_mp3)
        write_chunked(
            file=filename,
            samplerate=sample_rate,
            data=data,
            format="ogg",
            subtype="vorbis",
        )
        logger.warning(
            "TTS auxiliary (gTTS) will be utilized "
            f'instead of: {segment["tts_name"]}'
        )
        verify_saved_file_and_size(filename)
    except Exception as error_gtts:
        logger.error(f"gTTS fallback also failed: {str(error_gtts)}")
        sample_rate_aux = 22050
        duration = float(segment["end"]) - float(segment["start"])
        data = np.zeros(int(sample_rate_aux * duration)).astype(np.float32)
        write_chunked(
            filename, data, sample_rate_aux, format="ogg", subtype="vorbis"
        )
        logger.error("Audio will be replaced -> [silent audio].")
        verify_saved_file_and_size(filename)


def pad_array(array, sr):

    if isinstance(array, list):
        array = np.array(array)

    if not array.shape[0]:
        raise ValueError("The generated audio does not contain any data")

    valid_indices = np.where(np.abs(array) > 0.001)[0]

    if len(valid_indices) == 0:
        logger.debug(f"No valid indices: {array}")
        return array

    try:
        pad_indice = int(0.1 * sr)
        start_pad = max(0, valid_indices[0] - pad_indice)
        end_pad = min(len(array), valid_indices[-1] + 1 + pad_indice)
        padded_array = array[start_pad:end_pad]
        return padded_array
    except Exception as error:
        logger.error(str(error))
        return array


# =====================================
# EDGE TTS
# =====================================


# Urdu voices mapped as Hindi-compatible
URDU_TO_HINDI_MAP = {
    "hi-IN-GulNeural-Female": "ur-IN-GulNeural",
    "hi-IN-SalmanNeural-Male": "ur-IN-SalmanNeural",
    "hi-IN-AsadNeural-Male": "ur-PK-AsadNeural",
    "hi-IN-UzmaNeural-Female": "ur-PK-UzmaNeural",
}

# gTTS voices (Google cloud TTS)
GTTS_VOICES = ["Google-TTS-hi-IN"]

# OpenVoice profile prefix for virtual voices
OPENVOICE_PREFIX = "OpenVoice-"
OPENVOICE_PROFILES_DIR = "openvoice_profiles"


def save_openvoice_profile(speaker, se_tensor, speaker_name=None):
    """Save an OpenVoice speaker embedding to disk for reuse as a virtual TTS voice.

    Parameters:
        speaker (str): Speaker identifier like "SPEAKER_00"
        se_tensor (torch.Tensor): Speaker embedding tensor
        speaker_name (str): Optional human-readable name for the speaker
    """
    os.makedirs(OPENVOICE_PROFILES_DIR, exist_ok=True)

    if speaker_name is None:
        speaker_name = speaker

    safe_name = sanitize_file_name(speaker_name)
    profile_path = os.path.join(OPENVOICE_PROFILES_DIR, f"{safe_name}.pth")
    torch.save(se_tensor, profile_path)

    # Save metadata
    meta_path = os.path.join(OPENVOICE_PROFILES_DIR, f"{safe_name}_meta.json")
    meta = {
        "speaker": speaker,
        "speaker_name": speaker_name,
        "profile_file": f"{safe_name}.pth",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info(f"OpenVoice profile saved: {profile_path}")
    return profile_path


def get_openvoice_voices():
    """List available OpenVoice profiles as virtual TTS voice options.

    Returns a list of voice names with the OpenVoice prefix,
    suitable for adding to the TTS voice dropdown.
    """
    voices = []
    if not os.path.exists(OPENVOICE_PROFILES_DIR):
        return voices

    for filename in sorted(os.listdir(OPENVOICE_PROFILES_DIR)):
        if filename.endswith("_meta.json"):
            meta_path = os.path.join(OPENVOICE_PROFILES_DIR, filename)
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                speaker_name = meta.get("speaker_name", filename.replace("_meta.json", ""))
                voice_name = f"{OPENVOICE_PREFIX}{speaker_name}"
                if voice_name not in voices:
                    voices.append(voice_name)
            except Exception as error:
                logger.warning(f"Failed to load OpenVoice profile meta: {error}")

    return voices


def load_openvoice_profile(voice_name):
    """Load a saved OpenVoice speaker embedding from disk.

    Parameters:
        voice_name (str): The full voice name with prefix, e.g. "OpenVoice-Speaker 01"

    Returns:
        torch.Tensor: The speaker embedding, or None if not found.
    """
    if not voice_name.startswith(OPENVOICE_PREFIX):
        return None

    speaker_name = voice_name[len(OPENVOICE_PREFIX):]
    safe_name = sanitize_file_name(speaker_name)
    profile_path = os.path.join(OPENVOICE_PROFILES_DIR, f"{safe_name}.pth")

    if not os.path.exists(profile_path):
        logger.warning(f"OpenVoice profile not found: {profile_path}")
        return None

    device = os.environ.get("SONITR_DEVICE", "cpu")
    se = torch.load(profile_path, map_location=device)
    logger.info(f"Loaded OpenVoice profile: {profile_path}")
    return se


def resolve_openvoice_base_voice(tts_name):
    """Resolve the base Edge TTS voice for an OpenVoice virtual voice.

    Maps the speaker's language to an appropriate default Edge TTS voice.
    """
    default_male = "en-US-GuyNeural"
    default_female = "en-US-JennyNeural"
    # Default to a neutral voice; the tone color will be overridden by OpenVoice
    return default_male


def segments_edge_tts_with_openvoice(
    filtered_segments, TRANSLATE_AUDIO_TO, openvoice_se_map, is_gui
):
    """Generate TTS audio using Edge TTS, then apply OpenVoice tone color conversion.

    Parameters:
        filtered_segments (dict): Segments with OpenVoice voice assignments.
        TRANSLATE_AUDIO_TO (str): Target language code.
        openvoice_se_map (dict): Mapping from voice_name to target SE tensor.
        is_gui (bool): Whether GUI is active.
    """
    try:
        from openvoice.api import ToneColorConverter
    except ImportError:
        logger.error("OpenVoice package not installed. Cannot apply tone color conversion.")
        # Fall back to regular Edge TTS
        segments_egde_tts(filtered_segments, TRANSLATE_AUDIO_TO, is_gui)
        return

    # Load the OpenVoice model
    model_path_openvoice = "./OPENVOICE_MODELS"
    url_model_openvoice = "https://huggingface.co/myshell-ai/OpenVoice/resolve/main/checkpoints/converter"

    # Try v2 first, then v1
    model_path = os.path.join(model_path_openvoice, "v2")
    url_v2 = url_model_openvoice.replace("OpenVoice", "OpenVoiceV2").replace("checkpoints/", "")

    config_url = f"{url_v2}/config.json"
    checkpoint_url = f"{url_v2}/checkpoint.pth"

    config_path = download_manager(url=config_url, path=model_path)
    checkpoint_path = download_manager(url=checkpoint_url, path=model_path)

    device = os.environ.get("SONITR_DEVICE")
    tone_color_converter = ToneColorConverter(config_path, device=device)
    tone_color_converter.load_ckpt(checkpoint_path)

    encode_message = "@MyShell"
    max_retries = 3

    for segment in tqdm(filtered_segments["segments"], desc="OpenVoice TTS"):
        speaker = segment["speaker"]
        text = segment["text"]
        start = segment["start"]
        tts_name = segment["tts_name"]
        filename = f"audio/{start}.ogg"
        temp_file = filename[:-3] + "mp3"

        logger.info(f"{text} >> {filename} (OpenVoice)")

        # Step 1: Generate TTS audio with Edge TTS
        base_voice = resolve_openvoice_base_voice(tts_name)
        alt_voices = []
        tts_success = False
        last_error = None

        for attempt in range(max_retries):
            try:
                asyncio.run(
                    edge_tts.Communicate(text, base_voice).save(temp_file)
                )
                verify_saved_file_and_size(temp_file)

                data, sample_rate = sf.read(temp_file)
                data = pad_array(data, sample_rate)
                write_chunked(
                    file=filename,
                    samplerate=sample_rate,
                    data=data,
                    format="ogg",
                    subtype="vorbis",
                )
                verify_saved_file_and_size(filename)
                tts_success = True
                break
            except Exception as error:
                last_error = error
                if attempt < max_retries - 1:
                    if not alt_voices:
                        alt_voices = get_alt_edge_tts_voices(tts_name)
                    if alt_voices:
                        base_voice = alt_voices.pop(0)
                    else:
                        time.sleep((attempt + 1) * 2)

        if not tts_success:
            error_handling_in_tts(last_error, segment, TRANSLATE_AUDIO_TO, filename)
            continue

        # Step 2: Apply OpenVoice tone color conversion
        target_se = openvoice_se_map.get(tts_name)
        if target_se is not None:
            try:
                # Extract source SE from the generated TTS audio
                from openvoice import se_extractor

                source_se = se_extractor.get_se(
                    filename, tone_color_converter, vad=False
                )

                tone_color_converter.convert(
                    audio_src_path=filename,
                    src_se=source_se,
                    tgt_se=target_se,
                    output_path=filename,
                    message=encode_message,
                )
                logger.debug(f"OpenVoice tone color applied for {filename}")
            except Exception as error:
                logger.error(f"OpenVoice conversion failed for {filename}: {error}")
        else:
            logger.warning(f"No target SE found for voice {tts_name}, using base TTS audio")

    try:
        del tone_color_converter
        gc.collect()
        if device and "cuda" in str(device):
            torch.cuda.empty_cache()
    except Exception as error:
        logger.error(str(error))
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def edge_tts_voices_list():
    try:
        tts_voice_list = asyncio.new_event_loop().run_until_complete(
            edge_tts.list_voices()
        )
        formatted_voices = sorted(
            [f"{v['ShortName']}-{v['Gender']}" for v in tts_voice_list]
        )
        # Add Urdu voices as Hindi-compatible aliases
        formatted_voices.extend(URDU_TO_HINDI_MAP.keys())
        formatted_voices = sorted(set(formatted_voices))
    except Exception as error:
        logger.error(f"Can't get EDGE TTS voices: {error}")
        formatted_voices = []
    return formatted_voices


def gtts_voices_list():
    return list(GTTS_VOICES)


def resolve_edge_tts_voice(tts_name):
    """Resolve voice alias to real Edge TTS ShortName."""
    if tts_name in URDU_TO_HINDI_MAP:
        return URDU_TO_HINDI_MAP[tts_name]
    return "-".join(tts_name.split("-")[:-1])


def get_alt_edge_tts_voices(tts_name):
    """Get alternative Edge TTS voices for the same language."""
    voice = resolve_edge_tts_voice(tts_name)
    lang_prefix = voice.split("-")[0]
    try:
        tts_voice_list = asyncio.new_event_loop().run_until_complete(
            edge_tts.list_voices()
        )
        alt_voices = [
            v["ShortName"]
            for v in tts_voice_list
            if v["ShortName"].startswith(lang_prefix + "-")
            and v["ShortName"] != voice
        ]
        random.shuffle(alt_voices)
        return alt_voices
    except Exception as error:
        logger.warning(f"Could not fetch alternative voices: {error}")
        return []


def auto_select_voices(target_language, speaker_gender_map, tts_voices_list, manual_voice_map=None):
    """
    Auto-select gender-appropriate TTS voices for each speaker,
    while preserving manually assigned voices.

    Parameters:
        target_language (str): Target language code (e.g., "English (en)")
        speaker_gender_map (dict): {SPEAKER_00: "Male", SPEAKER_01: "Female", ...}
        tts_voices_list (list): Full list of available TTS voice names.
        manual_voice_map (dict): {SPEAKER_00: "en-US-GuyNeural-Male", ...}
            User-assigned voices to preserve (skip auto-selection for these).

    Returns:
        dict: {SPEAKER_00: "en-US-GuyNeural-Male", SPEAKER_01: "en-US-JennyNeural-Female", ...}
    """
    if manual_voice_map is None:
        manual_voice_map = {}

    # Extract language code from target_language string like "English (en)"
    import re
    lang_match = re.search(r"\((\w{2})\)", target_language)
    lang_code = lang_match.group(1) if lang_match else "en"

    # Filter out Urdu-to-Hindi alias keys (they look like hi-* but map to ur-*)
    alias_keys = set(URDU_TO_HINDI_MAP.keys())

    # Build gender-appropriate voice lists for this language
    male_voices = []
    female_voices = []
    for voice in tts_voices_list:
        if voice in alias_keys:
            continue
        if voice.endswith("-Male") and voice.startswith(lang_code + "-"):
            male_voices.append(voice)
        elif voice.endswith("-Female") and voice.startswith(lang_code + "-"):
            female_voices.append(voice)

    # Fallback to English if no voices found for the target language
    if not male_voices and not female_voices:
        for voice in tts_voices_list:
            if voice in alias_keys:
                continue
            if voice.endswith("-Male") and voice.startswith("en-"):
                male_voices.append(voice)
            elif voice.endswith("-Female") and voice.startswith("en-"):
                female_voices.append(voice)

    # Default fallback voices
    default_male = male_voices[0] if male_voices else "en-US-GuyNeural-Male"
    default_female = female_voices[0] if female_voices else "en-US-JennyNeural-Female"

    # Collect manually assigned voices to exclude from auto-selection pools
    already_used_voices = set(manual_voice_map.values())

    # Shuffle pools for variety, then assign unique voices per speaker
    random.shuffle(male_voices)
    random.shuffle(female_voices)

    voice_map = {}
    male_idx = 0
    female_idx = 0
    for speaker, gender in speaker_gender_map.items():
        # Preserve manual voice assignment if provided
        if speaker in manual_voice_map and manual_voice_map[speaker]:
            voice_map[speaker] = manual_voice_map[speaker]
            continue

        if gender == "Female":
            # Find next female voice not already in use
            assigned = False
            for _ in range(len(female_voices)):
                candidate = female_voices[female_idx % len(female_voices)]
                female_idx += 1
                if candidate not in already_used_voices:
                    voice_map[speaker] = candidate
                    already_used_voices.add(candidate)
                    assigned = True
                    break
            if not assigned:
                voice_map[speaker] = default_female
        else:
            # Find next male voice not already in use
            assigned = False
            for _ in range(len(male_voices)):
                candidate = male_voices[male_idx % len(male_voices)]
                male_idx += 1
                if candidate not in already_used_voices:
                    voice_map[speaker] = candidate
                    already_used_voices.add(candidate)
                    assigned = True
                    break
            if not assigned:
                voice_map[speaker] = default_male

    logger.info(f"Voice selection (preserving manual): {voice_map}")
    return voice_map


def segments_egde_tts(filtered_edge_segments, TRANSLATE_AUDIO_TO, is_gui):
    max_retries = 3
    for segment in tqdm(filtered_edge_segments["segments"]):
        speaker = segment["speaker"] # noqa
        text = segment["text"]
        start = segment["start"]
        tts_name = segment["tts_name"]

        # make the tts audio
        filename = f"audio/{start}.ogg"
        temp_file = filename[:-3] + "mp3"

        logger.info(f"{text} >> {filename}")

        voice = resolve_edge_tts_voice(tts_name)
        alt_voices = []
        success = False
        last_error = None

        for attempt in range(max_retries):
            try:
                asyncio.run(
                    edge_tts.Communicate(text, voice).save(temp_file)
                )
                verify_saved_file_and_size(temp_file)

                data, sample_rate = sf.read(temp_file)
                data = pad_array(data, sample_rate)

                # Save file
                write_chunked(
                    file=filename,
                    samplerate=sample_rate,
                    data=data,
                    format="ogg",
                    subtype="vorbis",
                )
                verify_saved_file_and_size(filename)
                success = True
                break

            except Exception as error:
                last_error = error
                if attempt < max_retries - 1:
                    if not alt_voices:
                        alt_voices = get_alt_edge_tts_voices(tts_name)
                    if alt_voices:
                        voice = alt_voices.pop(0)
                        logger.warning(
                            f"Voice {resolve_edge_tts_voice(tts_name)}"
                            f" failed, trying alt: {voice}"
                        )
                    else:
                        wait_time = (attempt + 1) * 2
                        logger.warning(
                            f"Edge TTS attempt {attempt + 1}/{max_retries}"
                            f" failed, retrying in {wait_time}s..."
                        )
                        time.sleep(wait_time)

        if not success:
            error_handling_in_tts(last_error, segment, TRANSLATE_AUDIO_TO, filename)


# =====================================
# GOOGLE TTS (gTTS)
# =====================================


def segments_gtts(filtered_gtts_segments, TRANSLATE_AUDIO_TO, is_gui):
    for segment in tqdm(filtered_gtts_segments["segments"]):
        speaker = segment["speaker"] # noqa
        text = segment["text"]
        start = segment["start"]
        tts_name = segment["tts_name"]

        filename = f"audio/{start}.ogg"
        temp_file = filename[:-3] + "mp3"

        logger.info(f"{text} >> {filename}")
        try:
            # Extract language code from voice name (e.g. Google-TTS-hi-IN -> hi)
            parts = tts_name.split("-")
            lang_code = parts[2] if len(parts) >= 3 else "hi"

            tts = gTTS(text=text, lang=lang_code)
            tts.save(temp_file)
            verify_saved_file_and_size(temp_file)

            data, sample_rate = sf.read(temp_file)
            data = pad_array(data, sample_rate)

            write_chunked(
                file=filename,
                samplerate=sample_rate,
                data=data,
                format="ogg",
                subtype="vorbis",
            )
            verify_saved_file_and_size(filename)

        except Exception as error:
            error_handling_in_tts(error, segment, TRANSLATE_AUDIO_TO, filename)


def seconds_to_hhmmss_ms(seconds):
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    milliseconds = int((seconds - int(seconds)) * 1000)
    return "%02d:%02d:%02d.%03d" % (hours, minutes, int(seconds), milliseconds)


def audio_trimming(audio_path, destination, start, end):
    if isinstance(start, (int, float)):
        start = seconds_to_hhmmss_ms(start)
    if isinstance(end, (int, float)):
        end = seconds_to_hhmmss_ms(end)

    if destination:
        file_directory = destination
    else:
        file_directory = os.path.dirname(audio_path)

    file_name = os.path.splitext(os.path.basename(audio_path))[0]
    file_ = f"{file_name}_trim.wav"
    # file_ = f'{os.path.splitext(audio_path)[0]}_trim.wav'
    output_path = os.path.join(file_directory, file_)

    # -t (duration from -ss) | -to (time stop) | -af silenceremove=1:0:-50dB (remove silence)
    command = f'ffmpeg -y -loglevel error -i "{audio_path}" -ss {start} -to {end} -acodec pcm_s16le -f wav "{output_path}"'
    run_command(command)

    return output_path


def convert_to_good_sample(audio_path: str = "", destination: str = ""):
    if destination:
        file_directory = destination
    else:
        file_directory = os.path.dirname(audio_path)

    file_name = os.path.splitext(os.path.basename(audio_path))[0]
    file_ = f"{file_name}_good_sample.wav"
    # file_ = f'{os.path.splitext(audio_path)[0]}_good_sample.wav'
    mono_path = os.path.join(file_directory, file_)  # get root

    command = f'ffmpeg -y -loglevel error -i "{audio_path}" -ac 1 -ar 22050 -sample_fmt s16 -f wav "{mono_path}"'
    run_command(command)

    return mono_path


def sanitize_file_name(file_name):
    import unicodedata

    # Normalize the string to NFKD form to separate combined characters into
    # base characters and diacritics
    normalized_name = unicodedata.normalize("NFKD", file_name)
    # Replace any non-ASCII characters or special symbols with an underscore
    sanitized_name = re.sub(r"[^\w\s.-]", "_", normalized_name)
    return sanitized_name


def create_wav_file_vc(
    sample_name="",  # name final file
    audio_wav="",  # path
    start=None,  # trim start
    end=None,  # trim end
    output_final_path="processed",
    get_vocals_dereverb=True,
):
    sample_name = sample_name if sample_name else "default_name"
    sample_name = sanitize_file_name(sample_name)
    audio_wav = audio_wav if isinstance(audio_wav, str) else audio_wav.name

    BASE_DIR = (
        "."  # os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )

    output_dir = os.path.join(BASE_DIR, "clean_song_output")  # remove content
    # remove_directory_contents(output_dir)

    if start or end:
        # Cut file
        audio_segment = audio_trimming(audio_wav, output_dir, start, end)
    else:
        # Complete file
        audio_segment = audio_wav

    from .mdx_net import process_uvr_task

    try:
        _, _, _, _, audio_segment = process_uvr_task(
            orig_song_path=audio_segment,
            main_vocals=True,
            dereverb=get_vocals_dereverb,
        )
    except Exception as error:
        logger.error(str(error))

    sample = convert_to_good_sample(audio_segment)

    sample_name = f"{sample_name}.wav"
    sample_rename = rename_file(sample, sample_name)

    copy_files(sample_rename, output_final_path)

    final_sample = os.path.join(output_final_path, sample_name)
    if os.path.exists(final_sample):
        logger.info(final_sample)
        return final_sample
    else:
        raise Exception(f"Error wav: {final_sample}")


# =====================================
# Select task TTS
# =====================================


def find_spkr(pattern, speaker_to_voice, segments):
    return [
        speaker
        for speaker, voice in speaker_to_voice.items()
        if pattern.match(voice) and any(
            segment["speaker"] == speaker for segment in segments
        )
    ]


def filter_by_speaker(speakers, segments):
    return {
        "segments": [
            segment
            for segment in segments
            if segment["speaker"] in speakers
        ]
    }


def audio_segmentation_to_voice(
    result_diarize,
    TRANSLATE_AUDIO_TO,
    is_gui,
    tts_voices=None,
    dereverb_automatic=True,
    delete_previous_automatic=True,
    speaker_gender_map=None,
    target_language="English (en)",
):
    if tts_voices is None:
        tts_voices = ["en-US-GuyNeural-Male"]

    remove_directory_contents("audio")

    # Build dynamic speaker-to-voice mapping from the voice list
    speaker_to_voice = {}
    for i, voice in enumerate(tts_voices):
        if voice:
            speaker_to_voice[f"SPEAKER_{i:02d}"] = voice

    # Override voices with gender-matched ones if gender map is provided
    if speaker_gender_map:
        try:
            # Only pass voices the user actually changed (not GUI defaults)
            # to auto_select_voices so it can assign gender-matched voices
            # for speakers the user did not explicitly configure.
            manual_voices = {}
            for spk, voice in speaker_to_voice.items():
                if spk in speaker_gender_map and voice not in _DEFAULT_EDGE_VOICE:
                    manual_voices[spk] = voice
            auto_voices = auto_select_voices(
                target_language, speaker_gender_map,
                edge_tts_voices_list() + gtts_voices_list(),
                manual_voice_map=manual_voices,
            )
            for speaker, voice in auto_voices.items():
                if speaker in speaker_to_voice:
                    speaker_to_voice[speaker] = voice
            logger.info(f"Gender-matched voices applied: {speaker_to_voice}")
        except Exception as e:
            logger.warning(f"Auto gender voice selection failed, using manual: {e}")

    # Assign speaker to segments without one using nearest-temporal-speaker
    # instead of blindly defaulting to SPEAKER_00
    all_segments = result_diarize["segments"]
    known_speaker_segments = [
        seg for seg in all_segments if "speaker" in seg
    ]
    for segment in all_segments:
        if "speaker" not in segment:
            assigned_speaker = "SPEAKER_00"
            if known_speaker_segments:
                seg_mid = (segment["start"] + segment.get("end", segment["start"])) / 2
                nearest = min(
                    known_speaker_segments,
                    key=lambda s: min(
                        abs(seg_mid - s["start"]),
                        abs(seg_mid - s.get("end", s["start"])),
                    ),
                )
                assigned_speaker = nearest["speaker"]
            segment["speaker"] = assigned_speaker
            logger.warning(
                f"NO SPEAKER DETECT in segment at {segment['start']:.1f}s, "
                f"assigned to nearest: {assigned_speaker} | text: {segment['text']}"
            )
        # Assign the TTS name
        segment["tts_name"] = speaker_to_voice[segment["speaker"]]

    # Find TTS method
    pattern_edge = re.compile(r".*-(Male|Female)$")
    pattern_gtts = re.compile(r"^Google-TTS-")
    pattern_openvoice = re.compile(r"^" + re.escape(OPENVOICE_PREFIX))

    all_segments = result_diarize["segments"]

    speakers_edge = find_spkr(pattern_edge, speaker_to_voice, all_segments)
    speakers_gtts = find_spkr(pattern_gtts, speaker_to_voice, all_segments)
    speakers_openvoice = find_spkr(pattern_openvoice, speaker_to_voice, all_segments)

    # Filter method in segments
    filtered_edge = filter_by_speaker(speakers_edge, all_segments)
    filtered_gtts = filter_by_speaker(speakers_gtts, all_segments)
    filtered_openvoice = filter_by_speaker(speakers_openvoice, all_segments)

    # Load OpenVoice profiles and build SE map for virtual voices
    openvoice_se_map = {}
    if filtered_openvoice["segments"]:
        for seg in filtered_openvoice["segments"]:
            voice_name = seg["tts_name"]
            if voice_name not in openvoice_se_map:
                se = load_openvoice_profile(voice_name)
                if se is not None:
                    openvoice_se_map[voice_name] = se

    # Infer
    if filtered_edge["segments"]:
        logger.info(f"EDGE TTS: {speakers_edge}")
        segments_egde_tts(filtered_edge, TRANSLATE_AUDIO_TO, is_gui)

    if filtered_gtts["segments"]:
        logger.info(f"Google TTS: {speakers_gtts}")
        segments_gtts(filtered_gtts, TRANSLATE_AUDIO_TO, is_gui)

    if filtered_openvoice["segments"] and openvoice_se_map:
        logger.info(f"OpenVoice TTS: {speakers_openvoice}")
        segments_edge_tts_with_openvoice(
            filtered_openvoice, TRANSLATE_AUDIO_TO, openvoice_se_map, is_gui
        )
    elif filtered_openvoice["segments"]:
        logger.warning(
            "OpenVoice voices selected but no profiles found. "
            "Falling back to default Edge TTS voices."
        )
        # Fall back to regular Edge TTS for these segments
        segments_egde_tts(filtered_openvoice, TRANSLATE_AUDIO_TO, is_gui)

    [result.pop("tts_name", None) for result in result_diarize["segments"]]
    return [speakers_edge, speakers_gtts]


def accelerate_segments(
    result_diarize,
    max_accelerate_audio,
    valid_speakers,
    acceleration_rate_regulation=False,
    folder_output="audio2",
):
    logger.info("Apply acceleration")

    (speakers_edge, speakers_gtts) = valid_speakers

    create_directories(f"{folder_output}/audio/")
    remove_directory_contents(f"{folder_output}/audio/")

    audio_files = []
    speakers_list = []

    max_count_segments_idx = len(result_diarize["segments"]) - 1

    for i, segment in tqdm(enumerate(result_diarize["segments"])):
        text = segment["text"] # noqa
        start = segment["start"]
        end = segment["end"]
        speaker = segment["speaker"]

        # find name audio
        filename = f"audio/{start}.ogg"

        # duration
        duration_true = end - start
        duration_tts = librosa.get_duration(filename=filename)

        # Accelerate percentage
        acc_percentage = duration_tts / duration_true

        # Smoth
        if acceleration_rate_regulation and acc_percentage >= 1.3:
            try:
                next_segment = result_diarize["segments"][
                    min(max_count_segments_idx, i + 1)
                ]
                next_start = next_segment["start"]
                next_speaker = next_segment["speaker"]
                duration_with_next_start = next_start - start

                if duration_with_next_start > duration_true:
                    extra_time = duration_with_next_start - duration_true

                    if speaker == next_speaker:
                        # half
                        smoth_duration = duration_true + (extra_time * 0.5)
                    else:
                        # 7/10
                        smoth_duration = duration_true + (extra_time * 0.7)
                    logger.debug(
                        f"Base acc: {acc_percentage}, "
                        f"smoth acc: {duration_tts / smoth_duration}"
                    )
                    acc_percentage = max(1.2, (duration_tts / smoth_duration))

            except Exception as error:
                logger.error(str(error))

        if acc_percentage > max_accelerate_audio:
            acc_percentage = max_accelerate_audio
        elif acc_percentage <= 1.15 and acc_percentage >= 0.8:
            acc_percentage = 1.0
        elif acc_percentage <= 0.79:
            acc_percentage = 0.8

        # Round
        acc_percentage = round(acc_percentage + 0.0, 1)

        # Format read if need
        if speaker in speakers_edge:
            info_enc = sf.info(filename).format
        else:
            info_enc = "OGG"

        # Apply aceleration or opposite to the audio file in folder_output folder
        if acc_percentage == 1.0 and info_enc == "OGG":
            copy_files(filename, f"{folder_output}{os.sep}audio")
        else:
            os.system(
                f"ffmpeg -y -loglevel panic -i {filename} -filter:a atempo={acc_percentage} {folder_output}/{filename}"
            )

        if logger.isEnabledFor(logging.DEBUG):
            duration_create = librosa.get_duration(
                filename=f"{folder_output}/{filename}"
            )
            logger.debug(
                f"acc_percen is {acc_percentage}, tts duration "
                f"is {duration_tts}, new duration is {duration_create}"
                f", for {filename}"
            )

        audio_files.append(f"{folder_output}/{filename}")
        speaker = "TTS Speaker {:02d}".format(int(speaker[-2:]) + 1)
        speakers_list.append(speaker)

    return audio_files, speakers_list


# =====================================
# Tone color converter
# =====================================


def se_process_audio_segments(
    source_seg, tone_color_converter, device, remove_previous_processed=True
):
    # list wav seg
    source_audio_segs = glob.glob(f"{source_seg}/*.wav")
    if not source_audio_segs:
        raise ValueError(
            f"No audio segments found in {str(source_audio_segs)}"
        )

    source_se_path = os.path.join(source_seg, "se.pth")

    # if exist not create wav
    if os.path.isfile(source_se_path):
        se = torch.load(source_se_path).to(device)
        logger.debug(f"Previous created {source_se_path}")
    else:
        se = tone_color_converter.extract_se(source_audio_segs, source_se_path)

    return se


def create_wav_vc(
    valid_speakers,
    segments_base,
    audio_name,
    max_segments=10,
    target_dir="processed",
    get_vocals_dereverb=False,
):
    # valid_speakers = list({item['speaker'] for item in segments_base})

    # Before function delete automatic delete_previous_automatic
    output_dir = os.path.join(".", target_dir)  # remove content
    # remove_directory_contents(output_dir)

    path_source_segments = []
    path_target_segments = []
    for speaker in valid_speakers:
        filtered_speaker = [
            segment
            for segment in segments_base
            if segment["speaker"] == speaker
        ]
        if len(filtered_speaker) > 4:
            filtered_speaker = filtered_speaker[1:]

        dir_name_speaker = speaker + audio_name
        dir_name_speaker_tts = "tts" + speaker + audio_name
        dir_path_speaker = os.path.join(output_dir, dir_name_speaker)
        dir_path_speaker_tts = os.path.join(output_dir, dir_name_speaker_tts)
        create_directories([dir_path_speaker, dir_path_speaker_tts])

        path_target_segments.append(dir_path_speaker)
        path_source_segments.append(dir_path_speaker_tts)

        # create wav
        max_segments_count = 0
        for seg in filtered_speaker:
            duration = float(seg["end"]) - float(seg["start"])
            if duration > 3.0 and duration < 18.0:
                logger.info(
                    f'Processing segment: {seg["start"]}, {seg["end"]}, {seg["speaker"]}, {duration}, {seg["text"]}'
                )
                name_new_wav = str(seg["start"])

                check_segment_audio_target_file = os.path.join(
                    dir_path_speaker, f"{name_new_wav}.wav"
                )

                if os.path.exists(check_segment_audio_target_file):
                    logger.debug(
                        "Segment vc source exists: "
                        f"{check_segment_audio_target_file}"
                    )
                    pass
                else:
                    create_wav_file_vc(
                        sample_name=name_new_wav,
                        audio_wav="audio.wav",
                        start=(float(seg["start"]) + 1.0),
                        end=(float(seg["end"]) - 1.0),
                        output_final_path=dir_path_speaker,
                        get_vocals_dereverb=get_vocals_dereverb,
                    )

                    file_name_tts = f"audio2/audio/{str(seg['start'])}.ogg"
                    # copy_files(file_name_tts, os.path.join(output_dir, dir_name_speaker_tts)
                    convert_to_good_sample(
                        file_name_tts, dir_path_speaker_tts
                    )

                max_segments_count += 1
                if max_segments_count == max_segments:
                    break

        if max_segments_count == 0:
            logger.info("Taking the first segment")
            seg = filtered_speaker[0]
            logger.info(
                f'Processing segment: {seg["start"]}, {seg["end"]}, {seg["speaker"]}, {seg["text"]}'
            )
            max_duration = float(seg["end"]) - float(seg["start"])
            max_duration = max(1.0, min(max_duration, 18.0))

            name_new_wav = str(seg["start"])
            create_wav_file_vc(
                sample_name=name_new_wav,
                audio_wav="audio.wav",
                start=(float(seg["start"])),
                end=(float(seg["start"]) + max_duration),
                output_final_path=dir_path_speaker,
                get_vocals_dereverb=get_vocals_dereverb,
            )

            file_name_tts = f"audio2/audio/{str(seg['start'])}.ogg"
            # copy_files(file_name_tts, os.path.join(output_dir, dir_name_speaker_tts)
            convert_to_good_sample(file_name_tts, dir_path_speaker_tts)

    logger.debug(f"Base: {str(path_source_segments)}")
    logger.debug(f"Target: {str(path_target_segments)}")

    return path_source_segments, path_target_segments


def toneconverter_openvoice(
    result_diarize,
    preprocessor_max_segments,
    remove_previous_process=True,
    get_vocals_dereverb=False,
    model="openvoice",
):
    audio_path = "audio.wav"
    # se_path = "se.pth"
    target_dir = "processed"
    create_directories(target_dir)

    from openvoice import se_extractor
    from openvoice.api import ToneColorConverter

    audio_name = f"{os.path.basename(audio_path).rsplit('.', 1)[0]}_{se_extractor.hash_numpy_array(audio_path)}"
    # se_path = os.path.join(target_dir, audio_name, 'se.pth')

    # create wav seg original and target

    valid_speakers = list(
        {item["speaker"] for item in result_diarize["segments"]}
    )

    logger.info("Openvoice preprocessor...")

    if remove_previous_process:
        remove_directory_contents(target_dir)

    path_source_segments, path_target_segments = create_wav_vc(
        valid_speakers,
        result_diarize["segments"],
        audio_name,
        max_segments=preprocessor_max_segments,
        get_vocals_dereverb=get_vocals_dereverb,
    )

    logger.info("Openvoice loading model...")
    model_path_openvoice = "./OPENVOICE_MODELS"
    url_model_openvoice = "https://huggingface.co/myshell-ai/OpenVoice/resolve/main/checkpoints/converter"

    if "v2" in model:
        model_path = os.path.join(model_path_openvoice, "v2")
        url_model_openvoice = url_model_openvoice.replace(
            "OpenVoice", "OpenVoiceV2"
        ).replace("checkpoints/", "")
    else:
        model_path = os.path.join(model_path_openvoice, "v1")
    create_directories(model_path)

    config_url = f"{url_model_openvoice}/config.json"
    checkpoint_url = f"{url_model_openvoice}/checkpoint.pth"

    config_path = download_manager(url=config_url, path=model_path)
    checkpoint_path = download_manager(
        url=checkpoint_url, path=model_path
    )

    device = os.environ.get("SONITR_DEVICE")
    tone_color_converter = ToneColorConverter(config_path, device=device)
    tone_color_converter.load_ckpt(checkpoint_path)

    logger.info("Openvoice tone color converter:")
    global_progress_bar = tqdm(total=len(result_diarize["segments"]), desc="Progress")

    for source_seg, target_seg, speaker in zip(
        path_source_segments, path_target_segments, valid_speakers
    ):
        # source_se_path = os.path.join(source_seg, 'se.pth')
        source_se = se_process_audio_segments(source_seg, tone_color_converter, device)
        # target_se_path = os.path.join(target_seg, 'se.pth')
        target_se = se_process_audio_segments(target_seg, tone_color_converter, device)

        # Save the target speaker profile for reuse as a virtual TTS voice
        try:
            speaker_idx = int(speaker.split("_")[-1]) + 1
            speaker_name = f"Speaker {speaker_idx:02d}"
            save_openvoice_profile(speaker, target_se, speaker_name=speaker_name)
        except Exception as profile_err:
            logger.warning(f"Could not save OpenVoice profile for {speaker}: {profile_err}")

        # Iterate throw segments
        encode_message = "@MyShell"
        filtered_speaker = [
            segment
            for segment in result_diarize["segments"]
            if segment["speaker"] == speaker
        ]
        for seg in filtered_speaker:
            src_path = (
                save_path
            ) = f"audio2/audio/{str(seg['start'])}.ogg"  # overwrite
            logger.debug(f"{src_path}")

            tone_color_converter.convert(
                audio_src_path=src_path,
                src_se=source_se,
                tgt_se=target_se,
                output_path=save_path,
                message=encode_message,
            )

            global_progress_bar.update(1)

    global_progress_bar.close()

    try:
        del tone_color_converter
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as error:
        logger.error(str(error))
        gc.collect()
        torch.cuda.empty_cache()


def toneconverter_freevc(
    result_diarize,
    remove_previous_process=True,
    get_vocals_dereverb=False,
):
    audio_path = "audio.wav"
    target_dir = "processed"
    create_directories(target_dir)

    from openvoice import se_extractor

    audio_name = f"{os.path.basename(audio_path).rsplit('.', 1)[0]}_{se_extractor.hash_numpy_array(audio_path)}"

    # create wav seg; original is target and dubbing is source
    valid_speakers = list(
        {item["speaker"] for item in result_diarize["segments"]}
    )

    logger.info("FreeVC preprocessor...")

    if remove_previous_process:
        remove_directory_contents(target_dir)

    path_source_segments, path_target_segments = create_wav_vc(
        valid_speakers,
        result_diarize["segments"],
        audio_name,
        max_segments=1,
        get_vocals_dereverb=get_vocals_dereverb,
    )

    logger.info("FreeVC loading model...")
    device_id = os.environ.get("SONITR_DEVICE")
    device = None if device_id == "cpu" else device_id
    try:
        from TTS.api import TTS
        tts = TTS(
            model_name="voice_conversion_models/multilingual/vctk/freevc24",
            progress_bar=False
        ).to(device)
    except Exception as error:
        logger.error(str(error))
        logger.error("Error loading the FreeVC model.")
        return

    logger.info("FreeVC process:")
    global_progress_bar = tqdm(total=len(result_diarize["segments"]), desc="Progress")

    for source_seg, target_seg, speaker in zip(
        path_source_segments, path_target_segments, valid_speakers
    ):

        filtered_speaker = [
            segment
            for segment in result_diarize["segments"]
            if segment["speaker"] == speaker
        ]

        files_and_directories = os.listdir(target_seg)
        wav_files = [file for file in files_and_directories if file.endswith(".wav")]
        original_wav_audio_segment = os.path.join(target_seg, wav_files[0])

        for seg in filtered_speaker:

            src_path = (
                  save_path
              ) = f"audio2/audio/{str(seg['start'])}.ogg"  # overwrite
            logger.debug(f"{src_path} - {original_wav_audio_segment}")

            wav = tts.voice_conversion(
                source_wav=src_path,
                target_wav=original_wav_audio_segment,
            )

            write_chunked(
                file=save_path,
                samplerate=tts.voice_converter.vc_config.audio.output_sample_rate,
                data=wav,
                format="ogg",
                subtype="vorbis",
            )

            global_progress_bar.update(1)

    global_progress_bar.close()

    try:
        del tts
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as error:
        logger.error(str(error))
        gc.collect()
        torch.cuda.empty_cache()


def toneconverter(
    result_diarize,
    preprocessor_max_segments,
    remove_previous_process=True,
    get_vocals_dereverb=False,
    method_vc="freevc"
):

    if method_vc == "freevc":
        if preprocessor_max_segments > 1:
            logger.info("FreeVC only uses one segment.")
        return toneconverter_freevc(
                    result_diarize,
                    remove_previous_process=remove_previous_process,
                    get_vocals_dereverb=get_vocals_dereverb,
                )
    elif "openvoice" in method_vc:
        return toneconverter_openvoice(
                    result_diarize,
                    preprocessor_max_segments,
                    remove_previous_process=remove_previous_process,
                    get_vocals_dereverb=get_vocals_dereverb,
                    model=method_vc,
                )


if __name__ == "__main__":
    from segments import result_diarize

    audio_segmentation_to_voice(
        result_diarize,
        TRANSLATE_AUDIO_TO="en",
        is_gui=True,
        tts_voices=[
            "en-US-GuyNeural-Male",
            "en-CA-ClaraNeural-Female",
            "en-GB-ThomasNeural-Male",
            "en-GB-SoniaNeural-Female",
            "en-NZ-MitchellNeural-Male",
            "en-GB-MaisieNeural-Female",
        ],
    )
