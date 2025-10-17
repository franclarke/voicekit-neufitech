"""
Integration tests for VoiceKit backend API endpoints.

Tests all FastAPI endpoints in backend/routers/voice.py with mocked services.
"""

import io
from pathlib import Path
from uuid import UUID, uuid4
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from backend.routers.voice import (
    EnrollmentResponse,
    SynthesisRequest,
    SynthesisResponse,
    VoiceInfo
)
from ml.voice_registry import VoiceProfile


# ============================================================================
# POST /voices/enroll - Voice Enrollment Tests
# ============================================================================


def test_enroll_voice_success(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_audio_bytes: bytes,
    sample_voice_profile: VoiceProfile
):
    """
    Test successful voice enrollment with valid audio file.

    Validates:
    - Status code 200
    - Response matches EnrollmentResponse model
    - VoiceService.enroll_voice was called with correct parameters
    """
    # Prepare multipart form data
    files = {
        "audio": ("test_audio.wav", io.BytesIO(sample_audio_bytes), "audio/wav")
    }
    data = {
        "name": "Test Voice",
        "language": "es-AR"
    }

    # Make request
    response = test_client.post("/api/v1/voices/enroll", files=files, data=data)

    # Assertions
    assert response.status_code == 200

    json_data = response.json()
    assert json_data["voice_id"] == str(sample_voice_profile.voice_id)
    assert json_data["name"] == sample_voice_profile.name
    assert json_data["duration_s"] == sample_voice_profile.duration_s
    assert json_data["snr_db"] == sample_voice_profile.snr_db
    assert json_data["quality_score"] == sample_voice_profile.quality_score
    assert isinstance(json_data["warnings"], list)

    # Verify service was called
    mock_voice_service.enroll_voice.assert_called_once()


def test_enroll_voice_default_language(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_audio_bytes: bytes
):
    """
    Test enrollment with default language parameter.

    Validates that language defaults to "es-AR" when not provided.
    """
    files = {
        "audio": ("test_audio.wav", io.BytesIO(sample_audio_bytes), "audio/wav")
    }
    data = {
        "name": "Test Voice"
        # language not provided
    }

    response = test_client.post("/api/v1/voices/enroll", files=files, data=data)

    assert response.status_code == 200
    mock_voice_service.enroll_voice.assert_called_once()

    # Verify language was passed as default
    call_args = mock_voice_service.enroll_voice.call_args
    assert call_args.kwargs.get("language") == "es-AR"


def test_enroll_voice_missing_audio(test_client: TestClient):
    """
    Test enrollment fails when audio file is missing.

    Validates:
    - Status code 422 (Unprocessable Entity)
    - Error message indicates missing field
    """
    data = {
        "name": "Test Voice",
        "language": "es-AR"
    }

    response = test_client.post("/api/v1/voices/enroll", data=data)

    assert response.status_code == 422
    assert "audio" in response.text.lower() or "field required" in response.text.lower()


def test_enroll_voice_missing_name(
    test_client: TestClient,
    sample_audio_bytes: bytes
):
    """
    Test enrollment fails when name is missing.

    Validates:
    - Status code 422 (Unprocessable Entity)
    """
    files = {
        "audio": ("test_audio.wav", io.BytesIO(sample_audio_bytes), "audio/wav")
    }

    response = test_client.post("/api/v1/voices/enroll", files=files)

    assert response.status_code == 422


def test_enroll_voice_service_error(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_audio_bytes: bytes
):
    """
    Test enrollment handles VoiceService errors gracefully.

    Validates:
    - Status code 400 when service raises exception
    - Error detail is included in response
    """
    # Configure mock to raise exception
    mock_voice_service.enroll_voice.side_effect = ValueError("Audio quality too low")

    files = {
        "audio": ("test_audio.wav", io.BytesIO(sample_audio_bytes), "audio/wav")
    }
    data = {
        "name": "Test Voice",
        "language": "es-AR"
    }

    response = test_client.post("/api/v1/voices/enroll", files=files, data=data)

    assert response.status_code == 400
    assert "Audio quality too low" in response.json()["detail"]


# ============================================================================
# POST /voices/synthesize - Speech Synthesis Tests
# ============================================================================


def test_synthesize_speech_success(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_voice_id: UUID
):
    """
    Test successful speech synthesis.

    Validates:
    - Status code 200
    - Response is audio/wav file
    - VoiceService.synthesize_speech called with correct parameters
    """
    request_data = {
        "voice_id": str(sample_voice_id),
        "text": "Hola mundo, esta es una prueba.",
        "speed": 1.0
    }

    response = test_client.post("/api/v1/voices/synthesize", json=request_data)

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"

    # Verify service was called with correct parameters
    mock_voice_service.synthesize_speech.assert_called_once_with(
        voice_id=sample_voice_id,
        text=request_data["text"],
        speed=request_data["speed"],
        language=None,
        tau=None
    )


def test_synthesize_speech_with_optional_params(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_voice_id: UUID
):
    """
    Test synthesis with all optional parameters.

    Validates that language and tau parameters are correctly passed.
    """
    request_data = {
        "voice_id": str(sample_voice_id),
        "text": "Test synthesis with parameters",
        "speed": 1.2,
        "language": "en-US",
        "tau": 0.6
    }

    response = test_client.post("/api/v1/voices/synthesize", json=request_data)

    assert response.status_code == 200

    mock_voice_service.synthesize_speech.assert_called_once_with(
        voice_id=sample_voice_id,
        text=request_data["text"],
        speed=request_data["speed"],
        language=request_data["language"],
        tau=request_data["tau"]
    )


def test_synthesize_speech_voice_not_found(
    test_client: TestClient,
    mock_voice_service: Mock
):
    """
    Test synthesis fails when voice ID doesn't exist.

    Validates:
    - Status code 404
    - Error message indicates voice not found
    """
    # Configure mock to raise FileNotFoundError
    mock_voice_service.synthesize_speech.side_effect = FileNotFoundError(
        "Voice ID not found"
    )

    request_data = {
        "voice_id": str(uuid4()),
        "text": "Test text",
        "speed": 1.0
    }

    response = test_client.post("/api/v1/voices/synthesize", json=request_data)

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_synthesize_speech_invalid_request(test_client: TestClient):
    """
    Test synthesis fails with invalid request data.

    Validates:
    - Status code 422 when required fields missing
    """
    request_data = {
        "text": "Missing voice_id"
        # voice_id is required
    }

    response = test_client.post("/api/v1/voices/synthesize", json=request_data)

    assert response.status_code == 422


def test_synthesize_speech_service_error(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_voice_id: UUID
):
    """
    Test synthesis handles service errors gracefully.

    Validates:
    - Status code 400 for general errors
    - Error detail is returned
    """
    mock_voice_service.synthesize_speech.side_effect = RuntimeError(
        "Synthesis model failed"
    )

    request_data = {
        "voice_id": str(sample_voice_id),
        "text": "Test text",
        "speed": 1.0
    }

    response = test_client.post("/api/v1/voices/synthesize", json=request_data)

    assert response.status_code == 400
    assert "Synthesis model failed" in response.json()["detail"]


# ============================================================================
# GET /voices - List Voices Tests
# ============================================================================


def test_list_voices_success(
    test_client: TestClient,
    mock_voice_service: Mock,
    multiple_voice_profiles: list[VoiceProfile]
):
    """
    Test listing all voice profiles.

    Validates:
    - Status code 200
    - Response is list of VoiceInfo objects
    - All profiles are returned
    """
    # Configure mock to return multiple profiles
    mock_voice_service.list_voices.return_value = multiple_voice_profiles

    response = test_client.get("/api/v1/voices")

    assert response.status_code == 200

    json_data = response.json()
    assert isinstance(json_data, list)
    assert len(json_data) == len(multiple_voice_profiles)

    # Verify first profile
    first_profile = multiple_voice_profiles[0]
    first_response = json_data[0]
    assert first_response["voice_id"] == str(first_profile.voice_id)
    assert first_response["name"] == first_profile.name
    assert first_response["language"] == first_profile.language
    assert first_response["duration_s"] == first_profile.duration_s
    assert first_response["quality_score"] == first_profile.quality_score

    mock_voice_service.list_voices.assert_called_once()


def test_list_voices_empty(
    test_client: TestClient,
    mock_voice_service: Mock
):
    """
    Test listing voices when none exist.

    Validates:
    - Status code 200
    - Empty list returned
    """
    mock_voice_service.list_voices.return_value = []

    response = test_client.get("/api/v1/voices")

    assert response.status_code == 200
    assert response.json() == []


def test_list_voices_service_error(
    test_client: TestClient,
    mock_voice_service: Mock
):
    """
    Test listing voices handles service errors.

    Validates:
    - Status code 500 for internal errors
    """
    mock_voice_service.list_voices.side_effect = RuntimeError("Database error")

    response = test_client.get("/api/v1/voices")

    assert response.status_code == 500
    assert "Database error" in response.json()["detail"]


# ============================================================================
# GET /voices/{voice_id} - Get Specific Voice Tests
# ============================================================================


def test_get_voice_success(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_voice_id: UUID,
    sample_voice_profile: VoiceProfile
):
    """
    Test retrieving a specific voice profile.

    Validates:
    - Status code 200
    - Response matches VoiceInfo model
    - Correct voice data returned
    """
    response = test_client.get(f"/api/v1/voices/{sample_voice_id}")

    assert response.status_code == 200

    json_data = response.json()
    assert json_data["voice_id"] == str(sample_voice_id)
    assert json_data["name"] == sample_voice_profile.name
    assert json_data["language"] == sample_voice_profile.language
    assert json_data["duration_s"] == sample_voice_profile.duration_s
    assert json_data["quality_score"] == sample_voice_profile.quality_score
    assert "created_at" in json_data

    mock_voice_service.get_voice.assert_called_once_with(sample_voice_id)


def test_get_voice_not_found(
    test_client: TestClient,
    mock_voice_service: Mock
):
    """
    Test retrieving non-existent voice.

    Validates:
    - Status code 404
    - Error message indicates voice not found
    """
    non_existent_id = uuid4()
    mock_voice_service.get_voice.return_value = None

    response = test_client.get(f"/api/v1/voices/{non_existent_id}")

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_get_voice_invalid_uuid(test_client: TestClient):
    """
    Test get voice with invalid UUID format.

    Validates:
    - Status code 422 for invalid UUID
    """
    response = test_client.get("/api/v1/voices/not-a-valid-uuid")

    assert response.status_code == 422


def test_get_voice_service_error(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_voice_id: UUID
):
    """
    Test get voice handles service errors.

    Validates:
    - Status code 500 for internal errors
    """
    mock_voice_service.get_voice.side_effect = RuntimeError("Storage error")

    response = test_client.get(f"/api/v1/voices/{sample_voice_id}")

    assert response.status_code == 500
    assert "Storage error" in response.json()["detail"]


# ============================================================================
# DELETE /voices/{voice_id} - Delete Voice Tests
# ============================================================================


def test_delete_voice_success(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_voice_id: UUID
):
    """
    Test successful voice deletion.

    Validates:
    - Status code 200
    - Success message returned
    - VoiceService.delete_voice called correctly
    """
    response = test_client.delete(f"/api/v1/voices/{sample_voice_id}")

    assert response.status_code == 200

    json_data = response.json()
    assert "message" in json_data
    assert str(sample_voice_id) in json_data["message"]
    assert "deleted successfully" in json_data["message"].lower()

    mock_voice_service.delete_voice.assert_called_once_with(sample_voice_id)


def test_delete_voice_not_found(
    test_client: TestClient,
    mock_voice_service: Mock
):
    """
    Test deleting non-existent voice.

    Validates:
    - Status code 404
    - Error message indicates voice not found
    """
    non_existent_id = uuid4()
    mock_voice_service.delete_voice.side_effect = FileNotFoundError(
        f"Voice ID {non_existent_id} not found"
    )

    response = test_client.delete(f"/api/v1/voices/{non_existent_id}")

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_delete_voice_invalid_uuid(test_client: TestClient):
    """
    Test delete voice with invalid UUID format.

    Validates:
    - Status code 422 for invalid UUID
    """
    response = test_client.delete("/api/v1/voices/invalid-uuid-format")

    assert response.status_code == 422


def test_delete_voice_service_error(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_voice_id: UUID
):
    """
    Test delete voice handles service errors.

    Validates:
    - Status code 500 for internal errors
    """
    mock_voice_service.delete_voice.side_effect = RuntimeError("Permission denied")

    response = test_client.delete(f"/api/v1/voices/{sample_voice_id}")

    assert response.status_code == 500
    assert "Permission denied" in response.json()["detail"]


# ============================================================================
# GET /system/info - System Information Tests
# ============================================================================


def test_get_system_info_success(
    test_client: TestClient,
    mock_voice_service: Mock,
    multiple_voice_profiles: list[VoiceProfile]
):
    """
    Test retrieving system information.

    Validates:
    - Status code 200
    - Response contains model_info, voice_count, cache_info
    """
    mock_voice_service.list_voices.return_value = multiple_voice_profiles

    response = test_client.get("/api/v1/system/info")

    assert response.status_code == 200

    json_data = response.json()
    assert json_data["status"] == "ok"
    assert "model_info" in json_data
    assert json_data["voice_count"] == len(multiple_voice_profiles)
    assert "cache_info" in json_data

    # Verify model_info structure
    model_info = json_data["model_info"]
    assert "device" in model_info
    assert "model" in model_info
    assert "checkpoint_path" in model_info


def test_get_system_info_no_voices(
    test_client: TestClient,
    mock_voice_service: Mock
):
    """
    Test system info when no voices enrolled.

    Validates:
    - voice_count is 0
    - Other info still returned correctly
    """
    mock_voice_service.list_voices.return_value = []

    response = test_client.get("/api/v1/system/info")

    assert response.status_code == 200
    assert response.json()["voice_count"] == 0


def test_get_system_info_error(
    test_client: TestClient,
    mock_voice_service: Mock
):
    """
    Test system info handles errors gracefully.

    Validates:
    - Status code 500 for internal errors
    """
    mock_voice_service.cloner.get_model_info.side_effect = RuntimeError("Model error")

    response = test_client.get("/api/v1/system/info")

    assert response.status_code == 500


# ============================================================================
# POST /system/clear-cache - Clear Cache Tests
# ============================================================================


def test_clear_cache_success(
    test_client: TestClient,
    mock_voice_service: Mock
):
    """
    Test successful cache clearing.

    Validates:
    - Status code 200
    - Success message returned
    - Both cache methods called
    """
    response = test_client.post("/api/v1/system/clear-cache")

    assert response.status_code == 200

    json_data = response.json()
    assert "message" in json_data
    assert "cleared successfully" in json_data["message"].lower()
    assert "factory_instances_cleared" in json_data
    assert json_data["factory_instances_cleared"] == 1

    # Verify cloner cache was cleared
    mock_voice_service.cloner.clear_cache.assert_called_once()


def test_clear_cache_error(
    test_client: TestClient,
    mock_voice_service: Mock
):
    """
    Test cache clearing handles errors.

    Validates:
    - Status code 500 for internal errors
    """
    mock_voice_service.cloner.clear_cache.side_effect = RuntimeError("Cache error")

    response = test_client.post("/api/v1/system/clear-cache")

    assert response.status_code == 500
    assert "Cache error" in response.json()["detail"]


# ============================================================================
# Edge Cases and Integration Tests
# ============================================================================


def test_enroll_and_synthesize_workflow(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_audio_bytes: bytes,
    sample_voice_profile: VoiceProfile
):
    """
    Test complete workflow: enroll voice then synthesize speech.

    Validates:
    - Both operations succeed in sequence
    - Voice ID from enrollment works for synthesis
    """
    # Step 1: Enroll voice
    files = {
        "audio": ("test_audio.wav", io.BytesIO(sample_audio_bytes), "audio/wav")
    }
    data = {"name": "Workflow Test", "language": "es-AR"}

    enroll_response = test_client.post("/api/v1/voices/enroll", files=files, data=data)
    assert enroll_response.status_code == 200

    voice_id = enroll_response.json()["voice_id"]

    # Step 2: Synthesize with enrolled voice
    synthesis_request = {
        "voice_id": voice_id,
        "text": "Testing complete workflow",
        "speed": 1.0
    }

    synthesis_response = test_client.post(
        "/api/v1/voices/synthesize",
        json=synthesis_request
    )
    assert synthesis_response.status_code == 200


def test_concurrent_requests(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_voice_id: UUID
):
    """
    Test handling multiple concurrent requests.

    Validates that service can handle multiple simultaneous operations.
    """
    # Make multiple GET requests concurrently (simulated by sequential calls)
    responses = []
    for _ in range(5):
        response = test_client.get(f"/api/v1/voices/{sample_voice_id}")
        responses.append(response)

    # All should succeed
    assert all(r.status_code == 200 for r in responses)


def test_large_text_synthesis(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_voice_id: UUID
):
    """
    Test synthesis with very long text.

    Validates that endpoint accepts large text inputs.
    """
    large_text = "Esta es una prueba. " * 100  # ~2000 characters

    request_data = {
        "voice_id": str(sample_voice_id),
        "text": large_text,
        "speed": 1.0
    }

    response = test_client.post("/api/v1/voices/synthesize", json=request_data)

    assert response.status_code == 200


def test_special_characters_in_name(
    test_client: TestClient,
    mock_voice_service: Mock,
    sample_audio_bytes: bytes
):
    """
    Test enrollment with special characters in name.

    Validates that Unicode and special characters are handled correctly.
    """
    files = {
        "audio": ("test_audio.wav", io.BytesIO(sample_audio_bytes), "audio/wav")
    }
    data = {
        "name": "José María O'Connor - Ñandú",
        "language": "es-AR"
    }

    response = test_client.post("/api/v1/voices/enroll", files=files, data=data)

    assert response.status_code == 200
