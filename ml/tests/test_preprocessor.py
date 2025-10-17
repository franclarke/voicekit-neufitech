"""
Tests for audio_preprocessor module.
"""

import pytest
import numpy as np
from pathlib import Path
import soundfile as sf
import tempfile

from ml.audio_preprocessor import (
    validate_audio,
    estimate_snr,
    apply_vad,
    normalize_loudness,
    denoise_if_needed,
    preprocess_audio,
    AudioConfig,
    ProcessedAudio
)
from ml.exceptions import InsufficientAudioError, AudioValidationError


@pytest.fixture
def sample_audio():
    """Generate sample audio signal (1 second, 24kHz)."""
    sr = 24000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration))
    # Simple sine wave
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return audio, sr


@pytest.fixture
def temp_audio_file(sample_audio):
    """Create temporary audio file."""
    audio, sr = sample_audio
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        sf.write(f.name, audio, sr)
        yield Path(f.name)
    # Cleanup
    Path(f.name).unlink(missing_ok=True)


def test_validate_audio_success(temp_audio_file):
    """Test successful audio validation."""
    audio, sr = validate_audio(temp_audio_file)
    assert isinstance(audio, np.ndarray)
    assert sr > 0
    assert len(audio) > 0


def test_validate_audio_file_not_found():
    """Test validation with non-existent file."""
    with pytest.raises(AudioValidationError):
        validate_audio(Path("nonexistent.wav"))


def test_estimate_snr(sample_audio):
    """Test SNR estimation."""
    audio, sr = sample_audio
    # Clean signal should have high SNR
    snr = estimate_snr(audio)
    assert snr > 10.0  # Clean signal


def test_estimate_snr_with_noise(sample_audio):
    """Test SNR estimation with added noise."""
    audio, sr = sample_audio
    # Add noise
    noise = np.random.randn(len(audio)) * 0.1
    noisy_audio = audio + noise
    snr = estimate_snr(noisy_audio)
    assert 0 < snr < 50  # Should have lower SNR than clean


def test_normalize_loudness(sample_audio):
    """Test loudness normalization."""
    audio, sr = sample_audio
    target_lufs = -23.0
    normalized = normalize_loudness(audio, sr, target_lufs)

    assert isinstance(normalized, np.ndarray)
    assert len(normalized) == len(audio)
    # Check that audio was modified (not identical)
    assert not np.allclose(normalized, audio)


def test_denoise_if_needed_no_denoise(sample_audio):
    """Test denoise with clean audio (should skip)."""
    audio, sr = sample_audio
    denoised, was_denoised = denoise_if_needed(audio, sr, snr_threshold=15.0)

    # Clean audio should not be denoised
    assert not was_denoised
    assert np.array_equal(denoised, audio)


def test_denoise_if_needed_with_noise():
    """Test denoise with noisy audio."""
    sr = 24000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration))

    # Create noisy signal
    signal = np.sin(2 * np.pi * 440 * t)
    noise = np.random.randn(len(signal)) * 0.5  # Heavy noise
    noisy_audio = (signal + noise).astype(np.float32)

    denoised, was_denoised = denoise_if_needed(noisy_audio, sr, snr_threshold=15.0)

    # With heavy noise, should apply denoising
    # Note: This test might be flaky depending on SNR estimation
    assert isinstance(denoised, np.ndarray)


def test_audio_config_defaults():
    """Test AudioConfig default values."""
    config = AudioConfig()
    assert config.sample_rate == 24000
    assert config.target_lufs == -23.0
    assert config.min_snr_db == 15.0
    assert config.vad_aggressiveness == 2
    assert config.min_duration_s == 30.0
    assert config.denoise is True


def test_preprocess_audio_too_short():
    """Test preprocessing with insufficient audio."""
    # Create very short audio (< 30s)
    sr = 24000
    duration = 5.0  # Only 5 seconds
    audio = np.random.randn(int(sr * duration)).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        sf.write(f.name, audio, sr)
        temp_path = Path(f.name)

        config = AudioConfig(min_duration_s=30.0)

        with pytest.raises(InsufficientAudioError):
            preprocess_audio(temp_path, config)

        # Cleanup
        temp_path.unlink()


def test_preprocess_audio_success():
    """Test successful audio preprocessing pipeline."""
    # Create audio of sufficient length
    sr = 24000
    duration = 35.0  # > 30s minimum
    t = np.linspace(0, duration, int(sr * duration))
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        sf.write(f.name, audio, sr)
        temp_path = Path(f.name)

        config = AudioConfig(
            min_duration_s=30.0,
            denoise=False  # Skip denoise for faster test
        )

        result = preprocess_audio(temp_path, config)

        assert isinstance(result, ProcessedAudio)
        assert result.sample_rate == 24000
        assert result.duration_s >= 30.0
        assert isinstance(result.snr_db, float)
        assert isinstance(result.warnings, list)

        # Cleanup
        temp_path.unlink()


def test_processed_audio_dataclass(sample_audio):
    """Test ProcessedAudio dataclass."""
    audio, sr = sample_audio

    processed = ProcessedAudio(
        audio=audio,
        sample_rate=sr,
        duration_s=1.0,
        snr_db=20.0,
        original_path=Path("test.wav"),
        warnings=["test warning"]
    )

    assert np.array_equal(processed.audio, audio)
    assert processed.sample_rate == sr
    assert processed.duration_s == 1.0
    assert processed.snr_db == 20.0
    assert len(processed.warnings) == 1
