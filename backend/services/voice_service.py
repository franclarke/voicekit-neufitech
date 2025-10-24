"""
Voice service for Chatterbox TTS integration.

This service handles voice enrollment and speech synthesis using Chatterbox TTS,
supporting both standard and faster (CUDA-optimized) versions.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from uuid import UUID, uuid4
from datetime import datetime
import hashlib

import numpy as np
import soundfile as sf
import torch

from ml.config import get_config
from ml.audio_preprocessor import AudioPreprocessor
from ml.tts import get_tts_provider
from ml.voice_registry import VoiceRegistry, VoiceProfile

logger = logging.getLogger(__name__)


class VoiceService:
    """
    Service for voice enrollment and synthesis with Chatterbox TTS.
    
    This service provides:
    - Voice enrollment from audio samples
    - Speech synthesis using enrolled voices
    - Voice profile management
    - Audio caching for performance
    """
    
    def __init__(
        self,
        voices_dir: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        device: str = "cuda",
        default_provider: str = "chatterbox",
    ):
        """
        Initialize voice service.
        
        Args:
            voices_dir: Directory for storing voice profiles
            cache_dir: Directory for caching synthesized audio
            device: Device for model inference ("cuda" or "cpu")
            default_provider: Default TTS provider ("chatterbox" or "chatterbox-faster")
        """
        # Load configuration
        self.config = get_config()
        
        # Set directories
        self.voices_dir = Path(voices_dir or self.config.voices_dir)
        self.cache_dir = Path(cache_dir or self.config.get("paths.cache_dir", "./data/cache"))
        
        # Create directories if needed
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.device = device if torch.cuda.is_available() else "cpu"
        self.default_provider = default_provider
        self.audio_preprocessor = AudioPreprocessor()
        self.registry = VoiceRegistry(voices_dir=self.voices_dir)
        
        logger.info(
            f"VoiceService initialized (device: {self.device}, "
            f"default_provider: {self.default_provider})"
        )
    
    def enroll_voice(
        self,
        audio_path: Path,
        name: str,
        language: str = "es-AR",
        provider: str = "chatterbox",
    ) -> VoiceProfile:
        """
        Enroll a new voice from reference audio.
        
        Args:
            audio_path: Path to reference audio file
            name: Name for the voice profile
            language: Language code (e.g., "es-AR", "en-US")
            provider: TTS provider to use ("chatterbox" or "chatterbox-faster")
            
        Returns:
            VoiceProfile with enrollment results
            
        Raises:
            ValueError: If audio quality is insufficient
            FileNotFoundError: If audio file not found
        """
        logger.info(f"Enrolling voice '{name}' from {audio_path}")
        
        # Validate provider
        if provider not in ["chatterbox", "chatterbox-faster"]:
            logger.warning(f"Invalid provider '{provider}', using 'chatterbox'")
            provider = "chatterbox"
        
        # Load and preprocess audio
        audio, sample_rate = sf.read(str(audio_path))
        
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)
        
        # Preprocess audio
        processed_audio, metrics = self.audio_preprocessor.process_for_enrollment(
            audio=audio,
            sample_rate=sample_rate,
            target_sample_rate=24000,  # Chatterbox uses 24kHz
        )
        
        # Check audio quality
        if metrics.duration_s < self.config.get("enrollment.min_voiced_duration_s", 20.0):
            raise ValueError(
                f"Insufficient voice content: {metrics.duration_s:.1f}s "
                f"(minimum: {self.config.get('enrollment.min_voiced_duration_s', 20.0)}s)"
            )
        
        if metrics.snr_db < self.config.get("audio.min_snr_db", 15.0):
            logger.warning(f"Low SNR detected: {metrics.snr_db:.1f} dB")
        
        # Generate voice ID
        voice_id = uuid4()
        
        # Create voice directory
        voice_dir = self.voices_dir / str(voice_id)
        voice_dir.mkdir(parents=True, exist_ok=True)
        
        # Save reference audio for Chatterbox
        ref_audio_path = voice_dir / "reference.wav"
        sf.write(ref_audio_path, processed_audio, 24000)
        
        # Create voice profile
        profile = VoiceProfile(
            voice_id=voice_id,
            name=name,
            language=language,
            provider=provider,
            duration_s=metrics.duration_s,
            snr_db=metrics.snr_db,
            quality_score=self._calculate_quality_score(metrics),
            created_at=datetime.now(),
            audio=processed_audio,  # Store processed audio
            warnings=metrics.warnings,
        )
        
        # Save profile to registry
        self.registry.save_voice(profile)
        
        logger.info(
            f"Voice '{name}' enrolled successfully (ID: {voice_id}, "
            f"quality: {profile.quality_score:.1f}/10)"
        )
        
        return profile
    
    def synthesize_speech(
        self,
        voice_id: UUID,
        text: str,
        speed: float = 1.0,
        language: Optional[str] = None,
        model: str = "chatterbox",
        params: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Synthesize speech using an enrolled voice with Chatterbox TTS.
        
        Args:
            voice_id: UUID of the enrolled voice
            text: Text to synthesize
            speed: Speech rate multiplier (0.5-2.0)
            language: Language code (default: voice profile language)
            model: TTS provider ("chatterbox" or "chatterbox-faster")
            params: Chatterbox parameters:
                   - cfg_weight: Classifier-free guidance (0.0-1.0)
                   - exaggeration: Voice characteristic strength (0.0-1.0)
                   
        Returns:
            Path to synthesized audio file
            
        Raises:
            FileNotFoundError: If voice_id not found
            ValueError: If parameters are invalid
        """
        logger.info(f"Synthesizing speech with voice {voice_id} using {model}")
        
        # Load voice profile
        profile = self.registry.load_voice(voice_id)
        if profile is None:
            raise FileNotFoundError(f"Voice ID {voice_id} not found")
        
        # Use profile language if not specified
        lang = language or profile.language
        
        # Validate model
        if model not in ["chatterbox", "chatterbox-faster"]:
            logger.warning(f"Model '{model}' not supported, using 'chatterbox'")
            model = "chatterbox"
        
        # Generate cache key
        cache_key = self._generate_cache_key(model, voice_id, text, params)
        cached_path = self.cache_dir / f"{cache_key}.wav"
        
        # Check cache
        if cached_path.exists():
            logger.info(f"Using cached synthesis: {cached_path}")
            return cached_path
        
        # Get TTS provider
        provider = get_tts_provider(provider_name=model)
        
        # Get reference audio path
        voice_dir = self.voices_dir / str(voice_id)
        ref_audio_path = voice_dir / "reference.wav"
        
        if not ref_audio_path.exists():
            raise FileNotFoundError(
                f"Reference audio not found for voice {voice_id}. "
                f"Please re-enroll the voice."
            )
        
        # Map language code to ISO 639-1 format
        lang_map = {
            "es-AR": "es", "es": "es",
            "en-US": "en", "en": "en",
            "fr": "fr", "de": "de",
            "it": "it", "pt": "pt",
            "zh": "zh", "ja": "ja",
            "ko": "ko", "ru": "ru",
            "ar": "ar", "hi": "hi",
        }
        language_id = lang_map.get(lang, "es")
        
        # Synthesize audio
        audio = provider.synthesize(
            text=text,
            language_id=language_id,
            audio_prompt_path=ref_audio_path,
            speed=speed,
            params=params
        )
        
        # Convert to numpy if needed
        if isinstance(audio, torch.Tensor):
            audio = audio.cpu().numpy()
        
        # Validate audio
        if audio is None or len(audio) == 0:
            raise ValueError(
                f"Chatterbox generated empty audio. This may indicate:\n"
                f"1. Chatterbox models not properly installed\n"
                f"2. Invalid reference audio\n"
                f"3. Text too short or invalid\n"
                f"Try: pip install chatterbox-tts --upgrade"
            )
        
        # Ensure audio is in correct format
        if audio.ndim > 1:
            audio = audio.squeeze()
        
        logger.info(f"Generated audio: {len(audio)} samples, {len(audio)/provider.sample_rate:.2f}s")
        
        # Save to cache
        sf.write(cached_path, audio, provider.sample_rate)
        logger.info(f"Speech synthesized and cached to: {cached_path}")
        
        return cached_path
    
    def list_voices(self) -> List[VoiceProfile]:
        """
        List all enrolled voice profiles.
        
        Returns:
            List of VoiceProfile objects
        """
        return self.registry.list_voices()
    
    def get_voice(self, voice_id: UUID) -> Optional[VoiceProfile]:
        """
        Get a specific voice profile.
        
        Args:
            voice_id: UUID of the voice
            
        Returns:
            VoiceProfile or None if not found
        """
        return self.registry.load_voice(voice_id)
    
    def delete_voice(self, voice_id: UUID) -> bool:
        """
        Delete a voice profile.
        
        Args:
            voice_id: UUID of the voice to delete
            
        Returns:
            True if deleted, False if not found
        """
        return self.registry.delete_voice(voice_id)
    
    def clear_cache(self) -> int:
        """
        Clear synthesis cache.
        
        Returns:
            Number of cached files removed
        """
        count = 0
        for cache_file in self.cache_dir.glob("*.wav"):
            try:
                cache_file.unlink()
                count += 1
            except Exception as e:
                logger.warning(f"Failed to delete cache file {cache_file}: {e}")
        
        logger.info(f"Cleared {count} cached synthesis files")
        return count
    
    def _generate_cache_key(
        self,
        model: str,
        voice_id: UUID,
        text: str,
        params: Optional[Dict[str, Any]]
    ) -> str:
        """
        Generate cache key for synthesis results.
        
        Cache key format: hash(model + voice_id + text + params)
        """
        # Create deterministic string representation
        params_str = str(sorted(params.items())) if params else ""
        cache_input = f"{model}_{voice_id}_{text}_{params_str}"
        
        # Generate hash
        return hashlib.sha256(cache_input.encode()).hexdigest()[:16]
    
    def _calculate_quality_score(self, metrics: Any) -> float:
        """
        Calculate voice quality score from audio metrics.
        
        Args:
            metrics: Audio preprocessing metrics
            
        Returns:
            Quality score (0-10)
        """
        score = 10.0
        
        # Penalize for low SNR
        if metrics.snr_db < 10:
            score -= 3.0
        elif metrics.snr_db < 15:
            score -= 2.0
        elif metrics.snr_db < 20:
            score -= 1.0
        
        # Penalize for short duration
        if metrics.duration_s < 10:
            score -= 2.0
        elif metrics.duration_s < 20:
            score -= 1.0
        
        # Penalize for warnings
        if metrics.warnings:
            score -= len(metrics.warnings) * 0.5
        
        return max(0.0, min(10.0, score))
