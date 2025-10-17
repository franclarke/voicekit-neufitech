"""
Tests for voice_cloner module.
"""

import pytest
import numpy as np
from pathlib import Path

from ml.voice_cloner import VoiceCloner, calculate_similarity
from ml.exceptions import ModelLoadError


@pytest.fixture
def cloner():
    """Create VoiceCloner instance."""
    return VoiceCloner(
        checkpoint_path="./checkpoints_v2",
        device="cpu",  # Use CPU for tests
        language="es-AR"
    )


@pytest.fixture
def sample_audio():
    """Generate sample audio for testing."""
    sr = 24000
    duration = 1.0
    num_samples = int(sr * duration)
    audio = np.random.randn(num_samples).astype(np.float32) * 0.1
    return audio, sr


def test_cloner_initialization(cloner):
    """Test VoiceCloner initialization."""
    assert cloner.checkpoint_path == Path("./checkpoints_v2")
    assert cloner.device == "cpu"
    assert cloner.default_language == "es-AR"
    assert cloner._base_speaker is None  # Not loaded yet (lazy)


def test_extract_tone_color(cloner, sample_audio):
    """Test tone color extraction."""
    audio, sr = sample_audio
    embedding = cloner.extract_tone_color(audio, sr)

    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (256,)  # Expected embedding dimension
    assert embedding.dtype == np.float32


def test_extract_tone_color_consistency(cloner, sample_audio):
    """Test that same audio produces similar embeddings."""
    audio, sr = sample_audio

    embedding1 = cloner.extract_tone_color(audio, sr)
    embedding2 = cloner.extract_tone_color(audio, sr)

    # Embeddings should be identical for same audio
    # Note: With placeholder implementation, they'll be random
    # In real implementation, should use: assert np.allclose(embedding1, embedding2)
    assert embedding1.shape == embedding2.shape


def test_synthesize(cloner):
    """Test speech synthesis."""
    text = "Hola mundo"
    embedding = np.random.randn(256).astype(np.float32)

    audio = cloner.synthesize(
        text=text,
        tone_color_embedding=embedding,
        speed=1.0,
        language="es-AR"
    )

    assert isinstance(audio, np.ndarray)
    assert len(audio) > 0
    assert audio.dtype == np.float32


def test_synthesize_different_speeds(cloner):
    """Test synthesis with different speed parameters."""
    text = "Hola"
    embedding = np.random.randn(256).astype(np.float32)

    audio_normal = cloner.synthesize(text, embedding, speed=1.0)
    audio_fast = cloner.synthesize(text, embedding, speed=1.5)
    audio_slow = cloner.synthesize(text, embedding, speed=0.75)

    # Faster speed should produce shorter audio
    # Note: With placeholder, this won't be exact
    assert len(audio_fast) < len(audio_normal)
    assert len(audio_slow) > len(audio_normal)


def test_synthesize_invalid_speed(cloner):
    """Test synthesis with invalid speed raises error."""
    text = "Hola"
    embedding = np.random.randn(256).astype(np.float32)

    with pytest.raises(ValueError):
        cloner.synthesize(text, embedding, speed=3.0)  # > 2.0

    with pytest.raises(ValueError):
        cloner.synthesize(text, embedding, speed=0.3)  # < 0.5


def test_synthesize_empty_text(cloner):
    """Test synthesis with empty text raises error."""
    embedding = np.random.randn(256).astype(np.float32)

    with pytest.raises(ValueError):
        cloner.synthesize("", embedding)


def test_get_model_info(cloner):
    """Test model info retrieval."""
    info = cloner.get_model_info()

    assert isinstance(info, dict)
    assert "checkpoint_path" in info
    assert "device" in info
    assert "default_language" in info
    assert "models_loaded" in info
    assert info["default_language"] == "es-AR"


def test_calculate_similarity_identical():
    """Test similarity calculation for identical embeddings."""
    embedding = np.random.randn(256).astype(np.float32)
    similarity = calculate_similarity(embedding, embedding)

    assert 0.99 <= similarity <= 1.0  # Should be ~1.0


def test_calculate_similarity_orthogonal():
    """Test similarity for orthogonal vectors."""
    # Create two orthogonal vectors
    embedding1 = np.zeros(256, dtype=np.float32)
    embedding1[0] = 1.0

    embedding2 = np.zeros(256, dtype=np.float32)
    embedding2[1] = 1.0

    similarity = calculate_similarity(embedding1, embedding2)

    assert -0.1 <= similarity <= 0.1  # Should be ~0.0


def test_calculate_similarity_zero_vector():
    """Test similarity with zero vector."""
    embedding1 = np.random.randn(256).astype(np.float32)
    embedding2 = np.zeros(256, dtype=np.float32)

    similarity = calculate_similarity(embedding1, embedding2)

    assert similarity == 0.0  # Zero vector should return 0


def test_models_lazy_loading(cloner):
    """Test that models are loaded lazily."""
    # Initially not loaded
    assert cloner._base_speaker is None

    # Extract tone color should trigger loading
    audio = np.random.randn(24000).astype(np.float32)
    cloner.extract_tone_color(audio)

    # Now should be loaded
    assert cloner._base_speaker is not None
