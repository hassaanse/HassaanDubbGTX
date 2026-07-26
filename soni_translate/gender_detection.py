import librosa
import numpy as np
import os
from .logging_setup import logger

# Gender classification thresholds (Hz)
# Male F0 range: ~85-165 Hz, Female F0 range: ~185-255 Hz
# Overlap zone: 165-185 Hz
MALE_CEILING = 165.0
FEMALE_FLOOR = 185.0
# Between MALE_CEILING and FEMALE_FLOOR, use voiced_ratio as tiebreaker
# Voices below 165 Hz are clearly male, above 185 Hz clearly female


def extract_speaker_audio(audio_path, segments, speaker_label, sr=16000):
    """Extract and concatenate all audio segments for a given speaker."""
    try:
        y, _ = librosa.load(audio_path, sr=sr)
    except Exception as e:
        logger.warning(f"Could not load audio for gender detection: {e}")
        return None

    speaker_segments = [
        seg for seg in segments if seg.get("speaker") == speaker_label
    ]
    if not speaker_segments:
        return None

    # Collect audio chunks for this speaker
    chunks = []
    for seg in speaker_segments:
        start_sample = int(seg["start"] * sr)
        end_sample = int(seg["end"] * sr)
        start_sample = max(0, start_sample)
        end_sample = min(len(y), end_sample)
        if end_sample > start_sample:
            chunk = y[start_sample:end_sample]
            # Require at least 0.5s for reliable pitch estimation
            if len(chunk) > sr * 0.5:
                chunks.append(chunk)

    if not chunks:
        return None

    return np.concatenate(chunks)


def estimate_pitch_and_voiced_ratio(y, sr=16000):
    """
    Estimate fundamental frequency (F0) and voiced ratio.

    Returns:
        tuple: (pitch_hz, voiced_ratio) or (None, 0.0)
    """
    if y is None or len(y) < sr * 0.5:
        return None, 0.0

    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y,
            fmin=82.0,               # ~B1, avoids subharmonics and vocal fry
            fmax=librosa.note_to_hz("C7"),  # ~2093 Hz
            sr=sr,
            frame_length=2048,
            hop_length=512,
        )
        # Total frames
        total_frames = len(f0)
        if total_frames == 0:
            return None, 0.0

        # Voiced ratio: fraction of frames with valid (non-NaN) pitch
        f0_voiced = f0[~np.isnan(f0)]
        voiced_ratio = len(f0_voiced) / total_frames

        if len(f0_voiced) == 0:
            return None, voiced_ratio

        # Use weighted average of 40th and 60th percentiles for a balanced
        # central estimate that is robust against pitch spikes (outliers)
        # while still accurately capturing the speaker's typical pitch.
        p40 = float(np.percentile(f0_voiced, 40))
        p60 = float(np.percentile(f0_voiced, 60))
        pitch = (p40 + p60) / 2.0
        return pitch, voiced_ratio

    except Exception as e:
        logger.warning(f"Pitch estimation failed: {e}")
        return None, 0.0


def classify_gender(pitch_hz, voiced_ratio=0.0):
    """
    Classify gender based on pitch and voiced ratio.

    Uses a three-zone system:
    - Below 165 Hz: Male (clear male range)
    - Above 185 Hz: Female (clear female range)
    - 165-185 Hz (overlap): Use voiced_ratio as tiebreaker
      (female voices tend to have more consistent voicing, higher ratio)
    """
    if pitch_hz is None:
        return "Male"  # conservative default

    if pitch_hz < MALE_CEILING:
        return "Male"
    elif pitch_hz > FEMALE_FLOOR:
        return "Female"
    else:
        # Overlap zone (165-185 Hz): use voiced_ratio as secondary signal
        # Female voices tend to have higher voiced_ratio (>0.7)
        # Male voices in this range typically have voiced_ratio < 0.7
        if voiced_ratio > 0.7:
            return "Female"
        return "Male"


def detect_speaker_genders(audio_path, result_diarize):
    """
    Detect the gender of each speaker in the diarization result.

    Parameters:
        audio_path (str): Path to the audio file (WAV).
        result_diarize (dict): Diarization result with 'segments' containing
                               'speaker', 'start', 'end' keys.

    Returns:
        dict: Mapping of speaker labels to gender strings.
              e.g. {"SPEAKER_00": "Male", "SPEAKER_01": "Female"}
    """
    if not os.path.exists(audio_path):
        logger.warning(f"Audio file not found for gender detection: {audio_path}")
        return {}

    segments = result_diarize.get("segments", [])
    if not segments:
        return {}

    # Find all unique speakers
    speakers = list(dict.fromkeys(
        seg.get("speaker", "SPEAKER_00") for seg in segments
    ))

    speaker_genders = {}
    for speaker in speakers:
        speaker_audio = extract_speaker_audio(audio_path, segments, speaker)
        pitch, voiced_ratio = estimate_pitch_and_voiced_ratio(speaker_audio)
        gender = classify_gender(pitch, voiced_ratio)
        speaker_genders[speaker] = gender
        logger.info(
            f"Speaker {speaker}: pitch={pitch:.1f}Hz, "
            f"voiced_ratio={voiced_ratio:.2f} -> {gender}"
            if pitch else f"Speaker {speaker}: no pitch detected -> {gender}"
        )

    return speaker_genders
