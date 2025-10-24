"""
Voice API endpoints for enrollment and synthesis.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Any
from uuid import UUID, uuid4
import sys

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Add ml module to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml.config import get_config
from ml.tts import get_provider_cache_info, get_tts_provider, clear_provider_cache
from ..services.voice_service import VoiceService

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(tags=["voice"])

# Initialize voice service (singleton pattern)
_voice_service: Optional[VoiceService] = None


def get_voice_service() -> VoiceService:
    """
    Get or create voice service instance.

    Uses centralized configuration from ml.config module.
    """
    global _voice_service
    if _voice_service is None:
        # Load centralized config
        config = get_config()

        logger.info(f"Initializing VoiceService with device: {config.device}")

        _voice_service = VoiceService(
            voices_dir=config.voices_dir,
            cache_dir=config.get("paths.cache_dir", "./data/cache"),
            device=config.device,
            default_provider="chatterbox",
        )
    return _voice_service


class EnrollmentResponse(BaseModel):
    """Response model for voice enrollment."""

    voice_id: UUID
    name: str
    duration_s: float
    snr_db: float
    quality_score: float
    warnings: list[str]
    provider: str  # TTS provider used


class SynthesisRequest(BaseModel):
    """Request model for speech synthesis."""

    voice_id: UUID
    text: str
    speed: float = 1.0
    language: Optional[str] = None
    model: str = "chatterbox"  # TTS provider: "chatterbox" or "chatterbox-faster"
    params: Optional[Dict[str, Any]] = None  # Model-specific parameters
    
    # Deprecated: ignored for backward compatibility
    tau: Optional[float] = None  # Legacy parameter (ignored)


class SynthesisResponse(BaseModel):
    """Response model for speech synthesis."""

    audio_path: str
    duration_s: float
    text_length: int


class VoiceInfo(BaseModel):
    """Voice profile information."""

    voice_id: UUID
    name: str
    language: str
    duration_s: float
    quality_score: float
    created_at: str
    provider: str  # TTS provider used for enrollment


@router.post("/voices/enroll", response_model=EnrollmentResponse)
async def enroll_voice(
    audio: UploadFile = File(..., description="Audio file (WAV/FLAC, 30s+ minimum)"),
    name: str = Form(..., description="Name for this voice profile"),
    language: str = Form("es-AR", description="Language code (es-AR, en-US, etc.)"),
    provider: str = Form("chatterbox", description="TTS provider (chatterbox or chatterbox-faster)"),
):
    """
    Enroll a new voice from reference audio.

    This endpoint:
    1. Preprocesses the uploaded audio (VAD, normalization, denoising)
    2. Extracts tone color embedding
    3. Saves voice profile for later synthesis

    Args:
        audio: Audio file containing reference voice (minimum 30s recommended)
        name: Display name for the voice profile
        language: Language code for synthesis

    Returns:
        Voice profile information including ID and quality metrics
    """
    try:
        service = get_voice_service()

        # Save uploaded file temporarily
        temp_dir = Path("./data/audios_raw")
        temp_dir.mkdir(parents=True, exist_ok=True)

        temp_file = temp_dir / f"upload_{uuid4()}.wav"

        try:
            # Write uploaded file
            content = await audio.read()
            temp_file.write_bytes(content)

            # Process enrollment
            logger.info(f"Starting enrollment for '{name}' with audio: {temp_file} using provider: {provider}")
            profile = service.enroll_voice(
                audio_path=temp_file,
                name=name,
                language=language,
                provider=provider
            )

            return EnrollmentResponse(
                voice_id=profile.voice_id,
                name=profile.name,
                duration_s=profile.duration_s,
                snr_db=profile.snr_db,
                quality_score=profile.quality_score,
                warnings=profile.warnings or [],
                provider=profile.provider,
            )

        finally:
            # Clean up temporary file
            if temp_file.exists():
                temp_file.unlink()

    except Exception as e:
        logger.error(f"Enrollment failed: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/voices/synthesize")
async def synthesize_speech(request: SynthesisRequest):
    """
    Synthesize speech using an enrolled voice with Chatterbox TTS.

    Args:
        request: Synthesis parameters including:
                - voice_id: UUID of enrolled voice
                - text: Text to synthesize
                - speed: Speech rate multiplier
                - language: Language code
                - model: TTS provider ("chatterbox" or "chatterbox-faster")
                - params: Chatterbox-specific parameters:
                  * {"cfg_weight": 0.0-1.0, "exaggeration": 0.0-1.0}

    Returns:
        FileResponse with synthesized audio (WAV format)
        
    Example:
        ```json
        {
            "voice_id": "uuid",
            "text": "Hola mundo",
            "model": "chatterbox",
            "params": {"cfg_weight": 0.5, "exaggeration": 0.6}
        }
        ```
    """
    try:
        service = get_voice_service()

        logger.info(
            f"Synthesizing speech for voice {request.voice_id} using {request.model}: "
            f"'{request.text[:50]}...'"
        )

        # Synthesize speech with Chatterbox TTS
        audio_path = service.synthesize_speech(
            voice_id=request.voice_id,
            text=request.text,
            speed=request.speed,
            language=request.language,
            model=request.model,
            params=request.params,
        )

        # Return audio file
        return FileResponse(
            audio_path,
            media_type="audio/wav",
            filename=f"synthesis_{request.model}_{request.voice_id}.wav"
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid parameters: {str(e)}")
    except Exception as e:
        logger.error(f"Synthesis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {str(e)}")


@router.get("/voices", response_model=list[VoiceInfo])
async def list_voices():
    """
    List all enrolled voice profiles.

    Returns:
        List of voice profile information
    """
    try:
        service = get_voice_service()
        profiles = service.list_voices()

        return [
            VoiceInfo(
                voice_id=p.voice_id,
                name=p.name,
                language=p.language,
                duration_s=p.duration_s,
                quality_score=p.quality_score,
                created_at=p.created_at.isoformat(),
                provider=p.provider,
            )
            for p in profiles
        ]

    except Exception as e:
        logger.error(f"Failed to list voices: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/voices/{voice_id}", response_model=VoiceInfo)
async def get_voice(voice_id: UUID):
    """
    Get information about a specific voice profile.

    Args:
        voice_id: UUID of the voice profile

    Returns:
        Voice profile information
    """
    try:
        service = get_voice_service()
        profile = service.get_voice(voice_id)

        if profile is None:
            raise HTTPException(status_code=404, detail=f"Voice ID {voice_id} not found")

        return VoiceInfo(
            voice_id=profile.voice_id,
            name=profile.name,
            language=profile.language,
            duration_s=profile.duration_s,
            quality_score=profile.quality_score,
            created_at=profile.created_at.isoformat(),
            provider=profile.provider,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get voice: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/voices/{voice_id}")
async def delete_voice(voice_id: UUID):
    """
    Delete a voice profile.

    Args:
        voice_id: UUID of the voice profile to delete

    Returns:
        Success message
    """
    try:
        service = get_voice_service()
        service.delete_voice(voice_id)

        return {"message": f"Voice {voice_id} deleted successfully"}

    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Voice ID {voice_id} not found")
    except Exception as e:
        logger.error(f"Failed to delete voice: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/system/info")
async def get_system_info():
    """
    Get system and model information.

    Returns:
        System status including device, cache size, and model info
    """
    try:
        service = get_voice_service()
        cache_info = get_provider_cache_info()

        return {
            "status": "ok",
            "device": service.device,
            "default_provider": service.default_provider,
            "voice_count": len(service.list_voices()),
            "cache_info": cache_info,
        }

    except Exception as e:
        logger.error(f"Failed to get system info: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/system/clear-cache")
async def clear_cache():
    """
    Clear both the factory cloner cache and source embedding cache.

    This frees memory by:
    - Clearing cached VoiceCloner instances from factory
    - Clearing source embedding cache within active cloner

    Returns:
        Success message with count of cleared instances
    """
    try:
        service = get_voice_service()

        # Clear source embedding cache in active cloner
        service.cloner.clear_cache()

        # Clear factory cache (all VoiceCloner instances)
        cleared_count = clear_cloner_cache()

        return {
            "message": "Cache cleared successfully",
            "factory_instances_cleared": cleared_count,
        }

    except Exception as e:
        logger.error(f"Failed to clear cache: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/system/providers")
async def get_providers_info():
    """
    Get information about available TTS providers and their metrics.
    
    Returns:
        Dictionary with provider information including:
        - Available providers
        - Cached provider instances
        - Per-provider metrics (latency, RTF, error rate)
        - VRAM usage (if CUDA available)
    """
    try:
        provider_cache = get_provider_cache_info()
        
        # Get metrics for each cached provider
        providers_metrics = {}
        
        for provider_name in ["chatterbox", "chatterbox-faster"]:
            try:
                provider = get_tts_provider(provider_name)
                info = provider.get_model_info()
                providers_metrics[provider_name] = info
            except Exception as e:
                logger.warning(f"Could not get info for {provider_name}: {e}")
                providers_metrics[provider_name] = {
                    "error": str(e),
                    "available": False
                }
        
        return {
            "available_providers": ["chatterbox", "chatterbox-faster"],
            "cache_info": provider_cache,
            "providers": providers_metrics
        }
    
    except Exception as e:
        logger.error(f"Failed to get providers info: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/system/providers/{provider_name}/metrics")
async def get_provider_metrics(provider_name: str):
    """
    Get detailed metrics for a specific TTS provider.
    
    Args:
        provider_name: Provider name ("chatterbox" or "chatterbox-faster")
        
    Returns:
        Detailed metrics including:
        - Synthesis count
        - Average latency
        - Real-Time Factor (RTF)
        - Error rate
        - VRAM usage (if CUDA)
    """
    try:
        if provider_name not in ["chatterbox", "chatterbox-faster"]:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown provider: {provider_name}. Available: chatterbox, chatterbox-faster"
            )
        
        provider = get_tts_provider(provider_name)
        info = provider.get_model_info()
        
        return {
            "provider": provider_name,
            "metrics": info.get("metrics", {}),
            "model_info": {k: v for k, v in info.items() if k != "metrics"}
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get metrics for {provider_name}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
