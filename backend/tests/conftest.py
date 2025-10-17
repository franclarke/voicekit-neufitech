"""
Pytest configuration and shared fixtures for backend tests.

This module provides reusable fixtures for testing the VoiceKit backend API.
"""

import io
from datetime import datetime
from pathlib import Path
from typing import Generator
from uuid import UUID, uuid4
from unittest.mock import Mock, MagicMock

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app import app
from backend.services.voice_service import VoiceService
from ml.voice_registry import VoiceProfile


@pytest.fixture
def sample_voice_id() -> UUID:
    """Provide a sample voice UUID for testing."""
    return UUID("12345678-1234-5678-1234-567812345678")


@pytest.fixture
def sample_voice_profile(sample_voice_id: UUID) -> VoiceProfile:
    """
    Create a sample VoiceProfile for testing.

    Returns:
        VoiceProfile with realistic test data
    """
    # Create a dummy embedding (256-dimensional as used by OpenVoice V2)
    embedding = torch.randn(256)

    return VoiceProfile(
        voice_id=sample_voice_id,
        name="Test Voice",
        embedding=embedding,
        language="es-AR",
        duration_s=60.5,
        snr_db=25.3,
        quality_score=8.5,
        created_at=datetime(2025, 1, 15, 10, 30, 0),
        warnings=["Audio slightly noisy but acceptable"]
    )


@pytest.fixture
def sample_audio_bytes() -> bytes:
    """
    Generate sample WAV audio bytes for file upload testing.

    Returns:
        Bytes representing a minimal valid WAV file
    """
    # Minimal WAV header (44 bytes) + some audio data
    # RIFF header
    wav_data = b'RIFF'
    wav_data += (36 + 1000).to_bytes(4, 'little')  # File size - 8
    wav_data += b'WAVE'

    # fmt subchunk
    wav_data += b'fmt '
    wav_data += (16).to_bytes(4, 'little')  # Subchunk size
    wav_data += (1).to_bytes(2, 'little')  # Audio format (PCM)
    wav_data += (1).to_bytes(2, 'little')  # Channels (mono)
    wav_data += (24000).to_bytes(4, 'little')  # Sample rate
    wav_data += (48000).to_bytes(4, 'little')  # Byte rate
    wav_data += (2).to_bytes(2, 'little')  # Block align
    wav_data += (16).to_bytes(2, 'little')  # Bits per sample

    # data subchunk
    wav_data += b'data'
    wav_data += (1000).to_bytes(4, 'little')  # Data size
    wav_data += b'\x00' * 1000  # Audio data (silence)

    return wav_data


@pytest.fixture
def mock_voice_service(
    sample_voice_profile: VoiceProfile,
    sample_voice_id: UUID
) -> Generator[Mock, None, None]:
    """
    Create a mock VoiceService for testing endpoints.

    This mock simulates all VoiceService methods without actual ML inference.

    Returns:
        Mock VoiceService instance with configured return values
    """
    service = Mock(spec=VoiceService)

    # Configure enroll_voice mock
    service.enroll_voice.return_value = sample_voice_profile

    # Configure synthesize_speech mock
    service.synthesize_speech.return_value = Path("./data/audios_synthesized/synthesis_test.wav")

    # Configure list_voices mock
    service.list_voices.return_value = [sample_voice_profile]

    # Configure get_voice mock
    service.get_voice.return_value = sample_voice_profile

    # Configure delete_voice mock (no return value, just success)
    service.delete_voice.return_value = None

    # Configure cloner mock for system endpoints
    mock_cloner = Mock()
    mock_cloner.get_model_info.return_value = {
        "device": "cpu",
        "model": "OpenVoice V2",
        "checkpoint_path": "./checkpoints_v2"
    }
    mock_cloner.clear_cache.return_value = None
    service.cloner = mock_cloner

    yield service


@pytest.fixture
def test_client(mock_voice_service: Mock) -> Generator[TestClient, None, None]:
    """
    Create a FastAPI TestClient with mocked VoiceService.

    This fixture patches the get_voice_service function to return the mock service.

    Returns:
        TestClient for making HTTP requests to the API
    """
    from backend.routers import voice
    from unittest.mock import patch

    # Patch get_voice_service to return our mock
    with patch.object(voice, 'get_voice_service', return_value=mock_voice_service):
        # Also patch cache functions for system endpoints
        with patch('backend.routers.voice.get_cache_info', return_value={
            "factory_cache_size": 1,
            "embedding_cache_size": 5
        }):
            with patch('backend.routers.voice.clear_cloner_cache', return_value=1):
                client = TestClient(app)
                yield client


@pytest.fixture
def multiple_voice_profiles(sample_voice_id: UUID) -> list[VoiceProfile]:
    """
    Create multiple voice profiles for list testing.

    Returns:
        List of 3 VoiceProfile instances with different data
    """
    profiles = []

    for i in range(3):
        embedding = torch.randn(256)
        profile = VoiceProfile(
            voice_id=uuid4() if i > 0 else sample_voice_id,
            name=f"Test Voice {i + 1}",
            embedding=embedding,
            language="es-AR" if i % 2 == 0 else "en-US",
            duration_s=60.0 + i * 10,
            snr_db=20.0 + i * 2,
            quality_score=7.0 + i,
            created_at=datetime(2025, 1, 15 + i, 10, 0, 0),
            warnings=[] if i == 0 else [f"Warning {i}"]
        )
        profiles.append(profile)

    return profiles


@pytest.fixture
def temp_audio_file(tmp_path: Path, sample_audio_bytes: bytes) -> Path:
    """
    Create a temporary audio file for testing.

    Args:
        tmp_path: Pytest's temporary directory fixture
        sample_audio_bytes: Audio data bytes

    Returns:
        Path to temporary WAV file
    """
    audio_file = tmp_path / "test_audio.wav"
    audio_file.write_bytes(sample_audio_bytes)
    return audio_file


@pytest.fixture
def mock_cache_info() -> dict:
    """
    Provide mock cache information for system endpoint tests.

    Returns:
        Dictionary with cache statistics
    """
    return {
        "factory_cache_size": 2,
        "embedding_cache_size": 10,
        "memory_mb": 512.5
    }
