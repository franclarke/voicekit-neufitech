"""
Tests for voice_registry module.
"""

import pytest
import numpy as np
from pathlib import Path
from uuid import uuid4
import tempfile
import shutil

from ml.voice_registry import VoiceRegistry, VoiceProfile
from ml.exceptions import VoiceNotFoundError


@pytest.fixture
def temp_voices_dir():
    """Create temporary directory for voice profiles."""
    temp_dir = Path(tempfile.mkdtemp())
    yield temp_dir
    # Cleanup
    shutil.rmtree(temp_dir)


@pytest.fixture
def registry(temp_voices_dir):
    """Create VoiceRegistry instance with temp directory."""
    return VoiceRegistry(temp_voices_dir)


@pytest.fixture
def sample_profile():
    """Create sample voice profile."""
    return VoiceProfile(
        voice_id=uuid4(),
        name="Test User",
        embedding=np.random.randn(256).astype(np.float32),
        language="es-AR",
        duration_s=45.5,
        snr_db=18.5,
        quality_score=8.2
    )


def test_registry_initialization(temp_voices_dir):
    """Test registry initialization creates directory."""
    voices_dir = temp_voices_dir / "voices"
    assert not voices_dir.exists()

    registry = VoiceRegistry(voices_dir)

    assert voices_dir.exists()
    assert registry.voices_dir == voices_dir


def test_save_voice(registry, sample_profile):
    """Test saving voice profile."""
    registry.save_voice(sample_profile)

    # Check that directory was created
    voice_dir = registry._get_voice_dir(sample_profile.voice_id)
    assert voice_dir.exists()

    # Check that files exist
    assert (voice_dir / "metadata.json").exists()
    assert (voice_dir / "embedding.npy").exists()


def test_load_voice(registry, sample_profile):
    """Test loading voice profile."""
    # Save first
    registry.save_voice(sample_profile)

    # Load
    loaded = registry.load_voice(sample_profile.voice_id)

    assert loaded.voice_id == sample_profile.voice_id
    assert loaded.name == sample_profile.name
    assert loaded.language == sample_profile.language
    assert loaded.duration_s == sample_profile.duration_s
    assert loaded.snr_db == sample_profile.snr_db
    assert loaded.quality_score == sample_profile.quality_score
    assert np.allclose(loaded.embedding, sample_profile.embedding)


def test_load_voice_not_found(registry):
    """Test loading non-existent voice raises error."""
    fake_id = uuid4()

    with pytest.raises(VoiceNotFoundError):
        registry.load_voice(fake_id)


def test_list_voices_empty(registry):
    """Test listing voices when none exist."""
    voices = registry.list_voices()

    assert isinstance(voices, list)
    assert len(voices) == 0


def test_list_voices(registry, sample_profile):
    """Test listing voices."""
    # Save multiple profiles
    profile1 = sample_profile
    profile2 = VoiceProfile(
        voice_id=uuid4(),
        name="User 2",
        embedding=np.random.randn(256).astype(np.float32),
        language="es-ES"
    )

    registry.save_voice(profile1)
    registry.save_voice(profile2)

    # List
    voices = registry.list_voices()

    assert len(voices) == 2
    voice_ids = {v.voice_id for v in voices}
    assert profile1.voice_id in voice_ids
    assert profile2.voice_id in voice_ids


def test_delete_voice(registry, sample_profile):
    """Test deleting voice profile."""
    # Save
    registry.save_voice(sample_profile)
    assert registry.voice_exists(sample_profile.voice_id)

    # Delete
    registry.delete_voice(sample_profile.voice_id)

    # Check deleted
    assert not registry.voice_exists(sample_profile.voice_id)

    with pytest.raises(VoiceNotFoundError):
        registry.load_voice(sample_profile.voice_id)


def test_delete_voice_not_found(registry):
    """Test deleting non-existent voice raises error."""
    fake_id = uuid4()

    with pytest.raises(VoiceNotFoundError):
        registry.delete_voice(fake_id)


def test_voice_exists(registry, sample_profile):
    """Test voice_exists method."""
    assert not registry.voice_exists(sample_profile.voice_id)

    registry.save_voice(sample_profile)

    assert registry.voice_exists(sample_profile.voice_id)


def test_voice_profile_to_dict(sample_profile):
    """Test VoiceProfile to_dict method."""
    data = sample_profile.to_dict()

    assert isinstance(data, dict)
    assert "voice_id" in data
    assert "name" in data
    assert "language" in data
    assert "duration_s" in data
    assert "snr_db" in data
    assert "quality_score" in data
    assert "created_at" in data

    assert data["name"] == sample_profile.name
    assert data["language"] == sample_profile.language


def test_save_and_load_roundtrip(registry):
    """Test that save/load preserves all data."""
    # Create profile with specific values
    original = VoiceProfile(
        voice_id=uuid4(),
        name="Roundtrip Test",
        embedding=np.array([1.0, 2.0, 3.0] * 85 + [1.0], dtype=np.float32),  # 256 elements
        language="es-AR",
        duration_s=60.5,
        snr_db=22.3,
        quality_score=9.1
    )

    # Save and load
    registry.save_voice(original)
    loaded = registry.load_voice(original.voice_id)

    # Verify all fields match
    assert loaded.voice_id == original.voice_id
    assert loaded.name == original.name
    assert loaded.language == original.language
    assert loaded.duration_s == original.duration_s
    assert loaded.snr_db == original.snr_db
    assert loaded.quality_score == original.quality_score
    assert np.allclose(loaded.embedding, original.embedding)

    # Timestamps should be preserved
    assert loaded.created_at == original.created_at
