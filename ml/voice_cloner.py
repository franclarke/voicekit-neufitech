"""
Voice cloning module using OpenVoice V2.

This module provides a simple wrapper over OpenVoice V2 for:
- Extracting tone color embeddings from reference audio
- Synthesizing speech with a given voice embedding
"""

from pathlib import Path
from typing import Optional, Dict, Any
import logging
import tempfile

import numpy as np
import torch
import soundfile as sf

from openvoice import se_extractor
from openvoice.api import ToneColorConverter
from melo.api import TTS

from .exceptions import ModelLoadError
from .audio_preprocessor import estimate_snr, apply_preemphasis, remove_preemphasis


logger = logging.getLogger(__name__)


# ============================================================================
# Pure utility functions (extracted from VoiceCloner class for better modularity)
# ============================================================================

def validate_audio_segment(
    segment: np.ndarray,
    sample_rate: int,
    min_duration: float = 2.0,
    max_duration: float = 20.0,
    min_snr: float = 10.0
) -> tuple:
    """
    Validate quality of an audio segment.

    Args:
        segment: Audio segment to validate
        sample_rate: Sample rate
        min_duration: Minimum acceptable duration (seconds)
        max_duration: Maximum acceptable duration (seconds)
        min_snr: Minimum acceptable SNR (dB)

    Returns:
        Tuple of (is_valid: bool, reason: str, metrics: dict)
    """
    duration = len(segment) / sample_rate
    snr = estimate_snr(segment)

    # Validation checks
    if duration < min_duration:
        return False, f"too short ({duration:.1f}s < {min_duration}s)", {"duration": duration, "snr": snr}

    if duration > max_duration:
        return False, f"too long ({duration:.1f}s > {max_duration}s)", {"duration": duration, "snr": snr}

    if snr < min_snr:
        return False, f"low SNR ({snr:.1f} dB < {min_snr} dB)", {"duration": duration, "snr": snr}

    # Check for silence or near-silence (RMS too low)
    rms = np.sqrt(np.mean(segment ** 2))
    if rms < 0.001:
        return False, f"near-silence (RMS: {rms:.6f})", {"duration": duration, "snr": snr, "rms": rms}

    return True, "valid", {"duration": duration, "snr": snr, "rms": rms}


def split_audio_intelligent(
    audio: np.ndarray,
    sample_rate: int,
    chunk_duration: float = 15.0,
    overlap: float = 2.0,
    min_snr: float = 10.0
) -> list:
    """
    Split long audio into overlapping chunks with quality validation.

    Args:
        audio: Audio signal
        sample_rate: Sample rate
        chunk_duration: Target chunk duration in seconds
        overlap: Overlap between chunks in seconds
        min_snr: Minimum SNR threshold for accepting chunks

    Returns:
        List of valid audio chunks (numpy arrays)
    """
    duration_s = len(audio) / sample_rate

    if duration_s <= chunk_duration:
        # Audio is short enough, return as single chunk
        return [audio]

    chunk_samples = int(chunk_duration * sample_rate)
    overlap_samples = int(overlap * sample_rate)
    stride = chunk_samples - overlap_samples

    chunks = []
    rejected_count = 0
    rejected_reasons = {}
    position = 0

    while position < len(audio):
        end = min(position + chunk_samples, len(audio))
        chunk = audio[position:end]

        # Validate chunk quality
        is_valid, reason, metrics = validate_audio_segment(
            chunk,
            sample_rate,
            min_duration=2.0,
            max_duration=20.0,
            min_snr=min_snr
        )

        if is_valid:
            logger.debug(
                f"✓ Chunk {len(chunks)+1} at {position/sample_rate:.1f}s: "
                f"duration={metrics['duration']:.1f}s, SNR={metrics['snr']:.1f}dB, "
                f"RMS={metrics['rms']:.4f}"
            )
            chunks.append(chunk)
        else:
            logger.warning(
                f"✗ Rejected chunk at {position/sample_rate:.1f}s: {reason}"
            )
            rejected_count += 1
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1

        position += stride

    if not chunks:
        # No valid chunks found, return original audio as fallback
        logger.warning(
            f"No valid chunks found (rejected {rejected_count} chunks). "
            f"Reasons: {rejected_reasons}. Using original audio as fallback."
        )
        return [audio]

    acceptance_rate = len(chunks) / (len(chunks) + rejected_count) * 100
    logger.info(
        f"Split audio into {len(chunks)} valid chunks from {duration_s:.1f}s audio "
        f"(acceptance rate: {acceptance_rate:.1f}%, rejected: {rejected_count})"
    )

    if rejected_reasons:
        logger.info(f"Rejection breakdown: {rejected_reasons}")

    return chunks


class VoiceCloner:
    """
    Wrapper for OpenVoice V2 voice cloning model.

    This class handles lazy loading of models and provides simple interfaces
    for tone color extraction and speech synthesis.
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        language: str = "es-AR",
        enable_watermark: bool = False,
        default_tau: float = 0.5,
        use_preemphasis: bool = True,
        preemphasis_coef: float = 0.97
    ):
        """
        Initialize VoiceCloner.

        Args:
            checkpoint_path: Path to OpenVoice V2 checkpoints
            device: Device to use ("cuda" or "cpu")
            language: Default language for synthesis (es-AR, en, etc.)
            enable_watermark: Enable audio watermarking (may slightly reduce quality)
            default_tau: Default tone conversion strength (0.3-0.7, higher = stronger cloning)
            use_preemphasis: Apply pre-emphasis before embedding extraction (improves high-freq representation)
            preemphasis_coef: Pre-emphasis coefficient (0.95-0.97 standard)

        Raises:
            ModelLoadError: If model loading fails
        """
        self.checkpoint_path = Path(checkpoint_path)

        # Auto-detect device: use CUDA if available and requested, else CPU
        if device == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
            cuda_device = torch.cuda.get_device_name(0)
            logger.info(f"CUDA available! Using GPU: {cuda_device}")
        else:
            self.device = "cpu"
            if device == "cuda":
                logger.warning("CUDA requested but not available. Falling back to CPU")

        # Map language codes to MeloTTS language codes
        lang_map = {
            "es-AR": "ES",
            "es": "ES",
            "en-US": "EN",
            "en": "EN",
            "fr": "FR",
            "zh": "ZH",
            "jp": "JP",
            "kr": "KR"
        }
        self.default_language = lang_map.get(language, "ES")

        # Tone conversion parameters
        self.enable_watermark = enable_watermark
        self.default_tau = default_tau

        # Advanced audio processing (Phase 3)
        self.use_preemphasis = use_preemphasis
        self.preemphasis_coef = preemphasis_coef

        # Paths to checkpoints
        self.ckpt_converter = self.checkpoint_path / "converter"

        # Models are loaded lazily
        self._base_speaker = None
        self._tone_converter = None
        self._se_extractor_model = "checkpoints_v2/base_speakers/ses"  # For SE extraction

        # Cache for source speaker embeddings (by language)
        # Avoids re-extracting the same MeloTTS speaker embedding every synthesis
        self._source_embedding_cache: Dict[str, torch.Tensor] = {}

        logger.info(
            f"VoiceCloner initialized (device: {self.device}, language: {self.default_language}, "
            f"tau: {self.default_tau}, watermark: {self.enable_watermark}, "
            f"preemphasis: {self.use_preemphasis})"
        )

    def _load_models(self):
        """
        Lazy load OpenVoice V2 models.

        This method loads the models only when first needed.

        Raises:
            ModelLoadError: If models cannot be loaded
        """
        if self._base_speaker is not None:
            return  # Already loaded

        try:
            logger.info("Loading OpenVoice V2 models...")

            # Load MeloTTS for base speech synthesis
            self._base_speaker = TTS(language=self.default_language, device=self.device)

            # Load ToneColorConverter for voice cloning
            self._tone_converter = ToneColorConverter(
                config_path=str(self.ckpt_converter / "config.json"),
                device=self.device,
                enable_watermark=self.enable_watermark
            )
            self._tone_converter.load_ckpt(str(self.ckpt_converter / "checkpoint.pth"))

            logger.info("Models loaded successfully")

        except Exception as e:
            raise ModelLoadError(f"Failed to load OpenVoice V2 models: {str(e)}")

    def extract_tone_color(
        self,
        audio: np.ndarray,
        sample_rate: int = 24000,
        skip_vad: bool = True
    ) -> np.ndarray:
        """
        Extract tone color embedding from reference audio.

        Args:
            audio: Reference audio signal (numpy array, mono, float32)
            sample_rate: Sample rate (should be 24000 for OpenVoice V2)
            skip_vad: Skip VAD/split processing (True if audio already preprocessed)

        Returns:
            Tone color embedding vector (shape: [256])

        Raises:
            ModelLoadError: If model loading fails
        """
        # Load models if not already loaded
        self._load_models()

        try:
            duration_s = len(audio) / sample_rate

            if skip_vad:
                # Audio already preprocessed - use intelligent splitting for long audio
                if duration_s > 60.0:
                    logger.info(
                        f"Long audio detected ({duration_s:.1f}s), using intelligent chunking "
                        f"(15s chunks, 2s overlap, SNR validation)"
                    )
                    chunks = split_audio_intelligent(audio, sample_rate)

                    # Extract embeddings from each chunk and average
                    temp_files = []
                    try:
                        chunk_paths = []
                        for i, chunk in enumerate(chunks):
                            # Apply pre-emphasis if enabled (Phase 3 optimization)
                            chunk_for_extraction = chunk
                            if self.use_preemphasis:
                                chunk_for_extraction = apply_preemphasis(chunk, self.preemphasis_coef)

                            tmp_file = tempfile.NamedTemporaryFile(suffix=f'_chunk{i}.wav', delete=False)
                            sf.write(tmp_file.name, chunk_for_extraction, sample_rate)
                            chunk_paths.append(tmp_file.name)
                            temp_files.append(tmp_file.name)
                            tmp_file.close()

                        if self.use_preemphasis:
                            logger.info(
                                f"Applied pre-emphasis (coef={self.preemphasis_coef:.2f}) to {len(chunks)} chunks"
                            )

                        logger.info(f"Extracting embeddings from {len(chunk_paths)} chunks...")
                        embedding = self._tone_converter.extract_se(chunk_paths)

                    finally:
                        # Clean up chunk files
                        for tf in temp_files:
                            if Path(tf).exists():
                                Path(tf).unlink()
                else:
                    # Short audio (< 60s) - direct extraction
                    logger.info(f"Short audio ({duration_s:.1f}s), using direct extraction")

                    # Apply pre-emphasis if enabled (Phase 3 optimization)
                    audio_for_extraction = audio
                    if self.use_preemphasis:
                        logger.info(f"Applying pre-emphasis (coef={self.preemphasis_coef:.2f}) before extraction")
                        audio_for_extraction = apply_preemphasis(audio, self.preemphasis_coef)

                    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                        tmp_path = tmp_file.name

                    try:
                        sf.write(tmp_path, audio_for_extraction, sample_rate)
                        embedding = self._tone_converter.extract_se([tmp_path])
                    finally:
                        if Path(tmp_path).exists():
                            Path(tmp_path).unlink()
            else:
                # Use se_extractor with VAD/split (for raw, unprocessed audio)
                logger.info("Extracting embedding with VAD/split processing (raw audio)")
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                    tmp_path = tmp_file.name

                try:
                    sf.write(tmp_path, audio, sample_rate)
                    result = se_extractor.get_se(
                        audio_path=tmp_path,
                        vc_model=self._tone_converter,
                        target_dir=str(self._se_extractor_model),
                        vad=True
                    )

                    # Extract just the embedding from the result
                    if isinstance(result, tuple):
                        embedding = result[0]
                    else:
                        embedding = result
                finally:
                    if Path(tmp_path).exists():
                        Path(tmp_path).unlink()

            # Keep as torch tensor (don't convert to numpy) - needed for ToneColorConverter
            # Just squeeze to remove extra dimensions if needed
            if hasattr(embedding, 'squeeze'):
                embedding = embedding.squeeze(0)  # Remove batch dimension if present

            # Ensure embedding is on CPU for storage (will be moved to device when used)
            if hasattr(embedding, 'cpu'):
                embedding = embedding.cpu()

            logger.info(f"Extracted tone color embedding (shape: {embedding.shape})")
            return embedding

        except Exception as e:
            raise ModelLoadError(f"Failed to extract tone color: {str(e)}")

    def synthesize(
        self,
        text: str,
        tone_color_embedding: np.ndarray,
        speed: float = 1.0,
        language: Optional[str] = None,
        tau: Optional[float] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Synthesize speech from text using tone color embedding.

        Args:
            text: Text to synthesize
            tone_color_embedding: Tone color embedding from reference voice
            speed: Speech rate multiplier (0.5-2.0)
            language: Language code (default: instance default)
            tau: Tone conversion strength (0.3-0.7, default: instance default)
                 Higher values = stronger voice cloning, lower = more generic
            **kwargs: Additional synthesis parameters

        Returns:
            Synthesized audio array (24kHz, mono, float32)

        Raises:
            ModelLoadError: If model loading fails
            ValueError: If parameters are invalid
        """
        self._load_models()

        if speed < 0.5 or speed > 2.0:
            raise ValueError(f"Speed must be between 0.5 and 2.0, got {speed}")

        if not text:
            raise ValueError("Text cannot be empty")

        # Use provided tau or instance default
        conversion_tau = tau if tau is not None else self.default_tau
        if not (0.0 <= conversion_tau <= 1.0):
            raise ValueError(f"tau must be between 0.0 and 1.0, got {conversion_tau}")

        lang = language or self.default_language

        try:
            # Create temporary directory for outputs
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_dir_path = Path(tmp_dir)
                src_path = tmp_dir_path / "tmp_source.wav"
                output_path = tmp_dir_path / "output.wav"

                # Step 1: Generate base audio with MeloTTS
                logger.info(f"Synthesizing text with MeloTTS ({lang})...")
                speaker_id = self._base_speaker.hps.data.spk2id[lang]
                self._base_speaker.tts_to_file(
                    text,
                    speaker_id,
                    str(src_path),
                    speed=speed
                )

                # Step 2: Get source embedding (use cache if available)
                # Cache key: language + speed (rounded to avoid floating point issues)
                cache_key = f"{lang}_{speed:.1f}"

                if cache_key in self._source_embedding_cache:
                    logger.info(f"Using cached source embedding for {cache_key}")
                    src_se = self._source_embedding_cache[cache_key]

                    # Ensure cached embedding is on correct device
                    if hasattr(src_se, 'device') and src_se.device.type != self.device:
                        logger.debug(f"Moving cached embedding from {src_se.device} to {self.device}")
                        src_se = src_se.to(self.device)
                else:
                    logger.info("Extracting source speaker embedding (will be cached)...")
                    src_result = se_extractor.get_se(
                        audio_path=str(src_path),
                        vc_model=self._tone_converter,
                        target_dir=str(self._se_extractor_model)
                    )

                    # Extract the embedding from result tuple
                    if isinstance(src_result, tuple):
                        src_se = src_result[0]
                    else:
                        src_se = src_result

                    # Ensure src_se has correct shape
                    if hasattr(src_se, 'squeeze'):
                        src_se = src_se.squeeze(0)  # Remove batch dimension
                    if len(src_se.shape) == 2:
                        src_se = src_se.unsqueeze(0)  # Add batch dimension back: [256, 1] -> [1, 256, 1]

                    # Ensure on correct device
                    if hasattr(src_se, 'to'):
                        src_se = src_se.to(self.device)

                    # Cache for future use
                    self._source_embedding_cache[cache_key] = src_se
                    logger.info(f"Cached source embedding for {cache_key}")

                # Ensure target embedding has correct shape [1, 256, 1] for ToneColorConverter
                # Convert numpy array to torch tensor if needed
                tgt_se = tone_color_embedding

                if isinstance(tgt_se, np.ndarray):
                    logger.debug(f"Converting target embedding from numpy to torch tensor")
                    tgt_se = torch.from_numpy(tgt_se).float()

                # Log original device
                original_device = tgt_se.device if hasattr(tgt_se, 'device') else "unknown"
                logger.debug(f"Target embedding original device: {original_device}")

                # CRITICAL: Move to same device as model (fixes CPU/CUDA mismatch)
                if hasattr(tgt_se, 'to'):
                    tgt_se = tgt_se.to(self.device)
                    logger.debug(f"Target embedding moved to: {self.device}")

                if len(tgt_se.shape) == 2:
                    # Add batch dimension: [256, 1] -> [1, 256, 1]
                    tgt_se = tgt_se.unsqueeze(0)
                elif len(tgt_se.shape) == 1:
                    # Need to add both dimensions: [256] -> [1, 256, 1]
                    tgt_se = tgt_se.unsqueeze(0).unsqueeze(-1)

                logger.debug(f"Target embedding final shape: {tgt_se.shape}, device: {tgt_se.device}")

                # Step 3: Apply tone color conversion from source to target
                logger.info(
                    f"Applying tone color conversion (tau={conversion_tau:.2f}) "
                    f"from source to target speaker..."
                )
                self._tone_converter.convert(
                    audio_src_path=str(src_path),
                    src_se=src_se,  # Embedding del audio generado por MeloTTS
                    tgt_se=tgt_se,  # Embedding del audio de referencia del usuario
                    output_path=str(output_path),
                    tau=conversion_tau,
                    message="@MyShell"
                )

                # Step 4: Load synthesized audio
                audio, sr = sf.read(str(output_path))

                logger.info(
                    f"Synthesized {len(audio)/sr:.2f}s of audio from {len(text)} characters "
                    f"(speed: {speed}, language: {lang})"
                )

                return audio.astype(np.float32)

        except Exception as e:
            raise ModelLoadError(f"Failed to synthesize speech: {str(e)}")

    def clear_cache(self):
        """
        Clear the source embedding cache.

        Useful for freeing memory if many different language/speed combinations
        have been used.
        """
        cache_size = len(self._source_embedding_cache)
        self._source_embedding_cache.clear()
        logger.info(f"Cleared source embedding cache ({cache_size} entries)")

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded models.

        Returns:
            Dictionary with model information
        """
        return {
            "checkpoint_path": str(self.checkpoint_path),
            "device": self.device,
            "default_language": self.default_language,
            "models_loaded": self._base_speaker is not None,
            "cuda_available": torch.cuda.is_available(),
            "cache_size": len(self._source_embedding_cache)
        }


def calculate_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two embeddings.

    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector

    Returns:
        Cosine similarity (0-1)
    """
    # Normalize vectors
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    # Calculate cosine similarity
    similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)

    return float(similarity)
