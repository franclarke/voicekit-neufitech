"""
Audio preprocessing module for VoiceKit.

This module provides functions for audio validation, cleaning, and normalization
following the OpenVoice V2 requirements and best practices.
"""

from pathlib import Path
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import logging

import numpy as np
import librosa
import soundfile as sf
import webrtcvad
import pyloudnorm as pyln
import noisereduce as nr
from scipy import signal

from .exceptions import InsufficientAudioError, LowQualityAudioError, AudioValidationError


logger = logging.getLogger(__name__)


@dataclass
class ProcessedAudio:
    """Container for processed audio data and metadata."""
    audio: np.ndarray
    sample_rate: int
    duration_s: float
    snr_db: float
    original_path: Path
    warnings: List[str]


@dataclass
class AudioConfig:
    """Configuration for audio preprocessing."""
    sample_rate: int = 24000
    target_lufs: float = -23.0
    min_snr_db: float = 15.0
    vad_aggressiveness: int = 2
    min_duration_s: float = 30.0
    denoise: bool = True
    denoise_prop_decrease: float = 0.5
    # Phase 3: Advanced settings
    use_wada_snr: bool = False
    use_preemphasis: bool = False
    preemphasis_coef: float = 0.97


def validate_audio(file_path: Path) -> Tuple[np.ndarray, int]:
    """
    Validate and load audio file.

    Args:
        file_path: Path to audio file

    Returns:
        Tuple of (audio array, sample rate)

    Raises:
        AudioValidationError: If file is invalid or cannot be loaded
    """
    if not file_path.exists():
        raise AudioValidationError(f"Audio file not found: {file_path}")

    try:
        audio, sr = librosa.load(file_path, sr=None, mono=False)  # type: ignore[arg-type]

        # Convert stereo to mono if needed
        if audio.ndim > 1:
            audio = librosa.to_mono(audio)

        if len(audio) == 0:
            raise AudioValidationError(f"Audio file is empty: {file_path}")

        logger.info(f"Loaded audio: {file_path} ({len(audio)/sr:.2f}s, {sr}Hz)")
        return audio, sr

    except Exception as e:
        raise AudioValidationError(f"Failed to load audio file {file_path}: {str(e)}")


def apply_preemphasis(audio: np.ndarray, coef: float = 0.97) -> np.ndarray:
    """
    Apply pre-emphasis filter to enhance high-frequency components.

    Pre-emphasis is commonly used in speech processing to:
    - Balance spectral energy across frequencies
    - Improve formant representation in high frequencies (2-4 kHz)
    - Enhance speaker-specific characteristics

    Formula: y[n] = x[n] - α * x[n-1]
    where α is typically 0.95-0.97

    Args:
        audio: Input audio signal
        coef: Pre-emphasis coefficient (0.95-0.97 for speech)

    Returns:
        Pre-emphasized audio signal
    """
    # Apply first-order FIR filter: y[n] = x[n] - coef * x[n-1]
    emphasized = np.append(audio[0], audio[1:] - coef * audio[:-1])

    logger.debug(f"Applied pre-emphasis (coef={coef:.2f})")
    return emphasized


def remove_preemphasis(audio: np.ndarray, coef: float = 0.97) -> np.ndarray:
    """
    Remove pre-emphasis filter (de-emphasis).

    Inverse operation of apply_preemphasis.
    Formula: x[n] = y[n] + α * x[n-1]

    Args:
        audio: Pre-emphasized audio signal
        coef: Pre-emphasis coefficient used in forward pass

    Returns:
        De-emphasized audio signal
    """
    # Apply inverse filter
    deemphasized = signal.lfilter([1], [1, -coef], audio)
    return deemphasized


def estimate_snr_wada(audio: np.ndarray, sample_rate: int) -> float:
    """
    Estimate SNR using WADA (Waveform Amplitude Distribution Analysis).

    WADA is more robust than energy-based SNR for:
    - Non-stationary noise
    - Speech with pauses
    - Low SNR conditions

    Based on: Lim et al. "Enhancement and bandwidth compression of noisy speech"
    Implementation uses amplitude histogram analysis.

    Args:
        audio: Audio signal
        sample_rate: Sample rate

    Returns:
        Estimated SNR in dB
    """
    # Normalize audio to [-1, 1]
    audio_norm = audio / (np.max(np.abs(audio)) + 1e-10)

    # Calculate amplitude histogram
    hist, bin_edges = np.histogram(np.abs(audio_norm), bins=100, range=(0, 1))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Cumulative distribution
    cumsum = np.cumsum(hist)
    total = cumsum[-1]

    # Find noise floor (first 10% of amplitude distribution)
    noise_threshold_idx = np.argmax(cumsum >= 0.1 * total)
    noise_level = bin_centers[noise_threshold_idx]

    # Find signal peak (90th percentile)
    signal_threshold_idx = np.argmax(cumsum >= 0.9 * total)
    signal_level = bin_centers[signal_threshold_idx]

    # Calculate SNR
    if noise_level > 0:
        snr_wada = 20 * np.log10(signal_level / (noise_level + 1e-10))
    else:
        snr_wada = 100.0  # Very high SNR

    # Clamp to reasonable range
    snr_wada = np.clip(snr_wada, 0, 100)

    logger.debug(
        f"WADA SNR: {snr_wada:.1f} dB "
        f"(noise_level={noise_level:.4f}, signal_level={signal_level:.4f})"
    )

    return float(snr_wada)


def estimate_snr(audio: np.ndarray, frame_length: int = 2048, use_wada: bool = False, sample_rate: int = 24000) -> float:
    """
    Estimate Signal-to-Noise Ratio.

    Supports two methods:
    - Energy-based (fast, default): Uses frame energy distribution
    - WADA (accurate): Uses waveform amplitude distribution analysis

    Args:
        audio: Audio signal
        frame_length: Frame size for analysis (energy-based method)
        use_wada: Use WADA method instead of energy-based
        sample_rate: Sample rate (required for WADA method)

    Returns:
        Estimated SNR in dB
    """
    if use_wada:
        return estimate_snr_wada(audio, sample_rate)

    # Energy-based method (fast, original implementation)
    # Calculate frame energies
    hop_length = frame_length // 2
    frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
    frame_energies = np.sum(frames ** 2, axis=0)

    # Sort energies
    sorted_energies = np.sort(frame_energies)

    # Estimate noise from bottom 20% of frames
    noise_threshold = int(len(sorted_energies) * 0.2)
    noise_energy = np.mean(sorted_energies[:noise_threshold])

    # Estimate signal from top 60% of frames
    signal_start = int(len(sorted_energies) * 0.4)
    signal_energy = np.mean(sorted_energies[signal_start:])

    # Calculate SNR
    if noise_energy > 0:
        snr = 10 * np.log10(signal_energy / noise_energy)
    else:
        snr = 100.0  # Very high SNR if no noise detected

    return float(snr)


def apply_vad(audio: np.ndarray, sample_rate: int, aggressiveness: int = 2) -> np.ndarray:
    """
    Apply Voice Activity Detection to remove silence.

    Args:
        audio: Audio signal
        sample_rate: Sample rate (must be 8000, 16000, 32000, or 48000 for VAD)
        aggressiveness: VAD aggressiveness (0-3, higher = more aggressive)

    Returns:
        Audio with silence removed
    """
    # Resample to supported rate if needed
    vad_sample_rates = [8000, 16000, 32000, 48000]
    vad_sr = min(vad_sample_rates, key=lambda x: abs(x - sample_rate))

    if sample_rate != vad_sr:
        audio_vad = librosa.resample(audio, orig_sr=sample_rate, target_sr=vad_sr)
    else:
        audio_vad = audio

    # Initialize VAD
    vad = webrtcvad.Vad(aggressiveness)

    # Frame parameters (30ms frames for VAD)
    frame_duration = 30  # ms
    frame_length = int(vad_sr * frame_duration / 1000)

    # Convert to 16-bit PCM
    audio_int16 = (audio_vad * 32768).astype(np.int16)

    # Process frames
    voiced_frames = []
    for i in range(0, len(audio_int16) - frame_length, frame_length):
        frame = audio_int16[i:i + frame_length]

        # Ensure frame is correct size
        if len(frame) < frame_length:
            break

        # Check if frame contains speech
        is_speech = vad.is_speech(frame.tobytes(), vad_sr)

        if is_speech:
            # If we're resampling, get original frame
            if sample_rate != vad_sr:
                orig_start = int(i * sample_rate / vad_sr)
                orig_length = int(frame_length * sample_rate / vad_sr)
                orig_frame = audio[orig_start:orig_start + orig_length]
                voiced_frames.append(orig_frame)
            else:
                voiced_frames.append(frame.astype(np.float32) / 32768.0)

    if not voiced_frames:
        logger.warning("No speech detected by VAD, returning original audio")
        return audio

    # Concatenate voiced frames
    audio_voiced = np.concatenate(voiced_frames)

    reduction_pct = (1 - len(audio_voiced) / len(audio)) * 100
    logger.info(f"VAD removed {reduction_pct:.1f}% of audio (silence)")

    return audio_voiced


def normalize_loudness(audio: np.ndarray, sample_rate: int, target_lufs: float = -23.0) -> np.ndarray:
    """
    Normalize audio loudness to target LUFS (EBU R128 standard).

    Args:
        audio: Audio signal
        sample_rate: Sample rate
        target_lufs: Target loudness in LUFS

    Returns:
        Loudness-normalized audio
    """
    # Minimum audio length required by pyloudnorm (0.4 seconds by default)
    min_length = int(0.4 * sample_rate)

    if len(audio) < min_length:
        logger.warning(f"Audio too short for loudness normalization ({len(audio)/sample_rate:.2f}s < 0.4s), using simple peak normalization")
        # Fallback to simple peak normalization to -3 dB
        peak = np.abs(audio).max()
        if peak > 0:
            # Normalize peak to -3 dB (0.708 linear amplitude)
            target_peak = 10 ** (-3 / 20)  # -3 dB in linear scale
            audio_normalized = audio * (target_peak / peak)
        else:
            audio_normalized = audio
        return audio_normalized
    
    # Create loudness meter
    meter = pyln.Meter(sample_rate)

    # Measure loudness
    loudness = meter.integrated_loudness(audio)

    # Normalize
    audio_normalized = pyln.normalize.loudness(audio, loudness, target_lufs)

    logger.info(f"Normalized loudness from {loudness:.1f} to {target_lufs:.1f} LUFS")

    return audio_normalized


def denoise_if_needed(
    audio: np.ndarray,
    sample_rate: int,
    snr_threshold: float = 15.0,
    prop_decrease: float = 0.5,
    use_wada: bool = False
) -> Tuple[np.ndarray, bool]:
    """
    Apply adaptive denoising based on SNR level.

    Denoising strength adapts to audio quality:
    - SNR < 10 dB: Aggressive denoising (prop_decrease=0.8)
    - 10 ≤ SNR < 15 dB: Moderate denoising (prop_decrease=0.6)
    - SNR ≥ 15 dB: No denoising (clean audio)

    Args:
        audio: Audio signal
        sample_rate: Sample rate
        snr_threshold: SNR threshold for applying denoise (default: 15.0)
        prop_decrease: Base noise reduction strength (overridden by adaptive logic)
        use_wada: Use WADA SNR estimation method (default: False)

    Returns:
        Tuple of (denoised audio, was_denoised)
    """
    snr = estimate_snr(audio, use_wada=use_wada, sample_rate=sample_rate)

    if snr < snr_threshold:
        # Adaptive denoising strength based on SNR
        if snr < 10.0:
            # Very noisy audio: aggressive denoising
            adaptive_prop = 0.8
            logger.info(f"Applying AGGRESSIVE denoise (SNR: {snr:.1f} dB < 10 dB, prop={adaptive_prop})")
        elif snr < 15.0:
            # Moderately noisy audio: balanced denoising
            adaptive_prop = 0.6
            logger.info(f"Applying MODERATE denoise (SNR: {snr:.1f} dB, prop={adaptive_prop})")
        else:
            # Fallback (shouldn't reach here due to threshold check)
            adaptive_prop = prop_decrease
            logger.info(f"Applying denoise (SNR: {snr:.1f} dB, prop={adaptive_prop})")

        audio_clean = nr.reduce_noise(
            y=audio,
            sr=sample_rate,
            stationary=True,
            prop_decrease=adaptive_prop
        )
        return audio_clean, True
    else:
        logger.info(f"Skipping denoise (SNR: {snr:.1f} dB >= {snr_threshold} dB)")
        return audio, False


def preprocess_audio(file_path: Path, config: AudioConfig) -> ProcessedAudio:
    """
    Complete audio preprocessing pipeline.

    Args:
        file_path: Path to audio file
        config: Preprocessing configuration

    Returns:
        ProcessedAudio object with cleaned audio and metadata

    Raises:
        InsufficientAudioError: If audio is too short
        AudioValidationError: If audio file is invalid
    """
    warnings = []

    # 1. Load and validate
    audio, sr = validate_audio(file_path)

    # 2. Resample to target sample rate
    if sr != config.sample_rate:
        logger.info(f"Resampling from {sr}Hz to {config.sample_rate}Hz")
        audio = librosa.resample(audio, orig_sr=sr, target_sr=config.sample_rate)
        sr = config.sample_rate

    # 2b. Validate original audio duration (before VAD)
    original_duration_s = len(audio) / sr
    if original_duration_s < config.min_duration_s:
        raise InsufficientAudioError(
            f"Audio too short: {original_duration_s:.1f}s (minimum: {config.min_duration_s}s)"
        )

    # 3. Apply VAD
    audio_voiced = apply_vad(audio, sr, config.vad_aggressiveness)

    # 4. Estimate SNR (pre-denoise)
    snr_db = estimate_snr(audio_voiced, use_wada=config.use_wada_snr, sample_rate=sr)

    # 5. Denoise if needed
    if config.denoise:
        audio_clean, was_denoised = denoise_if_needed(
            audio_voiced,
            sr,
            config.min_snr_db,
            config.denoise_prop_decrease,
            config.use_wada_snr
        )
        if was_denoised:
            warnings.append(f"Low SNR detected ({snr_db:.1f} dB), applied denoising")
    else:
        audio_clean = audio_voiced

    # 6. Loudness normalization
    audio_normalized = normalize_loudness(audio_clean, sr, config.target_lufs)

    # 7. Clip prevention
    peak = np.abs(audio_normalized).max()
    if peak > 0.99:
        audio_normalized = audio_normalized * (0.99 / peak)
        warnings.append(f"Clipping detected (peak: {peak:.3f}), applied normalization")

    # 8. Final validation
    duration_s = len(audio_normalized) / sr

    # After VAD, we need at least 20s of actual voice content
    # (original audio was already validated to have 30s+ before VAD)
    min_voiced_duration = 20.0
    if duration_s < min_voiced_duration:
        raise InsufficientAudioError(
            f"Insufficient voice content: {duration_s:.1f}s after removing silence "
            f"(minimum: {min_voiced_duration}s of actual speech required)"
        )

    # Warn if we lost significant content to VAD
    if duration_s < config.min_duration_s:
        silence_removed = original_duration_s - duration_s
        warnings.append(
            f"Audio duration after VAD: {duration_s:.1f}s "
            f"(removed {silence_removed:.1f}s of silence from {original_duration_s:.1f}s original)"
        )

    # 9. Re-estimate SNR on final audio
    final_snr = estimate_snr(audio_normalized, use_wada=config.use_wada_snr, sample_rate=sr)

    if final_snr < config.min_snr_db:
        warnings.append(
            f"Final SNR ({final_snr:.1f} dB) below recommended threshold ({config.min_snr_db} dB)"
        )

    logger.info(f"Preprocessing complete: {duration_s:.1f}s, SNR: {final_snr:.1f} dB")

    return ProcessedAudio(
        audio=audio_normalized,
        sample_rate=sr,
        duration_s=duration_s,
        snr_db=final_snr,
        original_path=file_path,
        warnings=warnings
    )


class AudioPreprocessor:
    """
    Audio preprocessor for voice enrollment.
    
    Provides audio validation, cleaning, and normalization
    optimized for voice cloning with Chatterbox TTS.
    """
    
    def __init__(self, config: Optional[AudioConfig] = None):
        """
        Initialize audio preprocessor.
        
        Args:
            config: Audio configuration (uses defaults if None)
        """
        self.config = config or AudioConfig()
        logger.info(f"AudioPreprocessor initialized (target_sr: {self.config.sample_rate}Hz)")
    
    def process_for_enrollment(
        self,
        audio: np.ndarray,
        sample_rate: int,
        target_sample_rate: int = 24000
    ) -> Tuple[np.ndarray, 'ProcessedAudio']:
        """
        Process audio for voice enrollment.
        
        Args:
            audio: Input audio array
            sample_rate: Sample rate of input audio
            target_sample_rate: Target sample rate for output
            
        Returns:
            Tuple of (processed audio, metrics)
        """
        # Save to temp file for processing
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            sf.write(tmp.name, audio, sample_rate)
            tmp_path = Path(tmp.name)
        
        try:
            # Process audio
            result = preprocess_audio(tmp_path, self.config)
            
            # Resample if needed
            if result.sample_rate != target_sample_rate:
                processed_audio = librosa.resample(
                    result.audio,
                    orig_sr=result.sample_rate,
                    target_sr=target_sample_rate
                )
            else:
                processed_audio = result.audio
            
            # Create updated metrics
            from dataclasses import replace
            metrics = replace(result, audio=processed_audio, sample_rate=target_sample_rate)
            
            return processed_audio, metrics
            
        finally:
            # Clean up temp file
            tmp_path.unlink(missing_ok=True)
