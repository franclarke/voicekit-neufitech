"""
Voice service for handling enrollment and synthesis operations.
"""

import logging
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4
import tempfile

import soundfile as sf

from ml.audio_preprocessor import preprocess_audio, AudioConfig
from ml.voice_cloner import VoiceCloner
from ml.voice_registry import VoiceRegistry, VoiceProfile

logger = logging.getLogger(__name__)


class VoiceService:
    """
    Service layer for voice operations.

    This class provides a high-level interface for:
    - Voice enrollment from audio files
    - Speech synthesis with enrolled voices
    - Voice profile management
    """

    def __init__(
        self,
        checkpoint_path: str,
        voices_dir: Path,
        device: str = "cpu",
        enable_watermark: bool = False,
        default_tau: float = 0.5,
        use_preemphasis: bool = True,
        preemphasis_coef: float = 0.97
    ):
        """
        Initialize VoiceService.

        Args:
            checkpoint_path: Path to OpenVoice V2 checkpoints
            voices_dir: Directory to store voice profiles
            device: Device to use ("cuda" or "cpu")
            enable_watermark: Enable audio watermarking
            default_tau: Default tone conversion strength (0.3-0.7)
            use_preemphasis: Apply pre-emphasis before embedding extraction
            preemphasis_coef: Pre-emphasis coefficient (0.95-0.97)
        """
        self.cloner = VoiceCloner(
            checkpoint_path=checkpoint_path,
            device=device,
            language="es-AR",
            enable_watermark=enable_watermark,
            default_tau=default_tau,
            use_preemphasis=use_preemphasis,
            preemphasis_coef=preemphasis_coef
        )

        self.registry = VoiceRegistry(voices_dir)

        self.audio_config = AudioConfig(
            sample_rate=24000,
            target_lufs=-23.0,
            min_snr_db=15.0,
            vad_aggressiveness=2,
            min_duration_s=30.0,
            denoise=True
        )

        # Create output directory for synthesized audio
        self.output_dir = Path("./data/audios_synthesized")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"VoiceService initialized (device: {device})")

    def enroll_voice(
        self,
        audio_path: Path,
        name: str,
        language: str = "es-AR"
    ) -> VoiceProfile:
        """
        Enroll a new voice from reference audio.

        Args:
            audio_path: Path to reference audio file
            name: Display name for the voice profile
            language: Language code for synthesis

        Returns:
            Created VoiceProfile

        Raises:
            InsufficientAudioError: If audio is too short
            LowQualityAudioError: If audio quality is too low
        """
        logger.info(f"Enrolling voice '{name}' from {audio_path}")

        # Step 1: Preprocess audio
        processed = preprocess_audio(audio_path, self.audio_config)

        logger.info(
            f"Audio preprocessed: {processed.duration_s:.1f}s, SNR: {processed.snr_db:.1f} dB"
        )

        # Step 2: Extract tone color embedding
        embedding = self.cloner.extract_tone_color(
            processed.audio,
            processed.sample_rate
        )

        # Step 3: Calculate quality score (simplified)
        quality_score = min(10.0, (processed.snr_db / 20.0) * 10)

        # Step 4: Create and save voice profile
        profile = VoiceProfile(
            voice_id=uuid4(),
            name=name,
            embedding=embedding,
            language=language,
            duration_s=processed.duration_s,
            snr_db=processed.snr_db,
            quality_score=quality_score,
            warnings=processed.warnings
        )

        self.registry.save_voice(profile)

        logger.info(f"Voice enrolled successfully: {profile.voice_id}")

        return profile

    def synthesize_speech(
        self,
        voice_id: UUID,
        text: str,
        speed: float = 1.0,
        language: Optional[str] = None,
        tau: Optional[float] = None
    ) -> Path:
        """
        Synthesize speech using an enrolled voice.

        Args:
            voice_id: UUID of the enrolled voice
            text: Text to synthesize
            speed: Speech rate multiplier (0.5-2.0)
            language: Language code (default: voice profile language)
            tau: Tone conversion strength (0.3-0.7, default: service default)

        Returns:
            Path to synthesized audio file

        Raises:
            FileNotFoundError: If voice_id not found
            ValueError: If parameters are invalid
        """
        logger.info(f"Synthesizing speech with voice {voice_id}")

        # Load voice profile
        profile = self.registry.load_voice(voice_id)

        if profile is None:
            raise FileNotFoundError(f"Voice ID {voice_id} not found")

        # Use profile language if not specified
        lang = language or profile.language

        # Map language code to MeloTTS code
        lang_map = {
            "es-AR": "ES",
            "es": "ES",
            "en-US": "EN",
            "en": "EN",
        }
        melo_lang = lang_map.get(lang, "ES")

        # Synthesize speech
        audio = self.cloner.synthesize(
            text=text,
            tone_color_embedding=profile.embedding,
            speed=speed,
            language=melo_lang,
            tau=tau
        )

        # Save synthesized audio
        output_path = self.output_dir / f"synthesis_{voice_id}.wav"
        sf.write(output_path, audio, self.audio_config.sample_rate)

        logger.info(f"Speech synthesized and saved to: {output_path}")

        return output_path

    def list_voices(self) -> list[VoiceProfile]:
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
            voice_id: UUID of the voice profile

        Returns:
            VoiceProfile or None if not found
        """
        return self.registry.load_voice(voice_id)

    def delete_voice(self, voice_id: UUID):
        """
        Delete a voice profile.

        Args:
            voice_id: UUID of the voice profile to delete

        Raises:
            FileNotFoundError: If voice_id not found
        """
        self.registry.delete_voice(voice_id)
        logger.info(f"Voice {voice_id} deleted")
