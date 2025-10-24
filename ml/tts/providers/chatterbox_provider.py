"""
Chatterbox TTS provider implementation for VoiceKit.

This module implements the TTSProvider interface for Chatterbox multilingual TTS,
which uses zero-shot voice cloning with direct audio prompts (no pre-computed embeddings).

Chatterbox supports:
- Zero-shot voice cloning with audio prompts
- Multilingual synthesis (100+ languages)
- Fast inference with CUDA optimizations
- CFG (Classifier-Free Guidance) and exaggeration controls
"""

from typing import Optional, Dict, Any, Union
from pathlib import Path
import logging
import time

import numpy as np
import torch
import torchaudio as ta

from ..tts_provider import TTSProvider, TTSProviderMetrics

logger = logging.getLogger(__name__)


class ChatterboxProvider:
    """
    Chatterbox TTS provider implementation.
    
    This provider uses Chatterbox's zero-shot multilingual TTS with direct
    audio prompts, eliminating the need for pre-computed embeddings.
    
    Key features:
    - Zero-shot voice cloning with audio_prompt_path
    - 100+ languages supported
    - CFG weight control for guidance strength
    - Exaggeration control for voice characteristics
    """
    
    # Provider metadata
    name = "chatterbox"
    sample_rate = 24000
    supports_embeddings = False  # Chatterbox uses audio prompts directly
    
    def __init__(
        self,
        device: str = "cuda",
        default_cfg_weight: float = 0.5,
        default_exaggeration: float = 0.5,
        use_faster: bool = True
    ):
        """
        Initialize Chatterbox provider.
        
        Args:
            device: Device to use ("cuda" or "cpu")
            default_cfg_weight: Default classifier-free guidance weight (0.0-1.0)
                               Higher = stronger guidance, 0.0 = no guidance
            default_exaggeration: Default voice characteristic exaggeration (0.0-1.0)
                                 Higher = more exaggerated voice characteristics
            use_faster: Use the faster fork with CUDA optimizations (if available)
        """
        self.device = device
        self.default_cfg_weight = default_cfg_weight
        self.default_exaggeration = default_exaggeration
        self.use_faster = use_faster
        
        # Lazy load model
        self._model = None
        
        # Metrics tracking
        self.metrics = TTSProviderMetrics()
        
        version_str = "faster fork" if use_faster else "standard"
        logger.info(
            f"ChatterboxProvider initialized ({version_str}, device: {device}, "
            f"cfg_weight: {default_cfg_weight}, exaggeration: {default_exaggeration})"
        )
    
    def _load_model(self):
        """Lazy load Chatterbox model."""
        if self._model is not None:
            return
        
        try:
            logger.info("Loading Chatterbox multilingual TTS model...")
            
            import os
            
            # CRITICAL: Set environment variable before any transformers imports
            os.environ["TRANSFORMERS_ATTN_IMPLEMENTATION"] = "eager"
            
            # Comprehensive monkey patch to force eager attention and bypass validation
            from transformers import PretrainedConfig, AutoConfig
            
            # 1. Replace output_attentions property to bypass validation
            def _get_output_attentions(self):
                return self.__dict__.get('_output_attentions', False)
            
            def _set_output_attentions(self, value):
                self.__dict__['_output_attentions'] = value
            
            PretrainedConfig.output_attentions = property(_get_output_attentions, _set_output_attentions)
            
            # 2. Force attn_implementation to always be 'eager' in from_pretrained
            original_from_pretrained = AutoConfig.from_pretrained
            
            @classmethod
            def patched_from_pretrained(cls, *args, **kwargs):
                kwargs['attn_implementation'] = 'eager'
                config = original_from_pretrained(*args, **kwargs)
                config.attn_implementation = 'eager'
                return config
            
            AutoConfig.from_pretrained = patched_from_pretrained
            
            # 3. Force eager in __init__
            original_init = PretrainedConfig.__init__
            
            def patched_init(self, **kwargs):
                kwargs['attn_implementation'] = 'eager'
                original_init(self, **kwargs)
                self.__dict__['attn_implementation'] = 'eager'
            
            PretrainedConfig.__init__ = patched_init
            
            logger.info("Applied transformers compatibility patch (forced eager attention)")
            
            # Import here to avoid dependency issues if chatterbox not installed
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            
            self._model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
            
            logger.info("Chatterbox model loaded successfully")
            
        except ImportError as e:
            raise ImportError(
                "Chatterbox TTS not installed. Install with:\n"
                "  pip install chatterbox-tts\n"
                "Or for faster CUDA version:\n"
                "  pip install git+https://github.com/rsxdalv/chatterbox.git@faster"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to load Chatterbox model: {str(e)}") from e
    
    def extract_tone_color(
        self,
        audio: np.ndarray,
        sample_rate: int = 24000,
        skip_vad: bool = True
    ) -> Optional[np.ndarray]:
        """
        Chatterbox doesn't use pre-computed embeddings.
        
        Returns None as Chatterbox uses audio prompts directly during synthesis.
        """
        logger.info(
            "ChatterboxProvider doesn't use embeddings. "
            "Use audio_prompt_path in synthesize() instead."
        )
        return None
    
    def synthesize(
        self,
        text: str,
        *,
        language_id: str = "es",
        tone_color_embedding: Optional[np.ndarray] = None,
        audio_prompt_path: Optional[Union[str, Path]] = None,
        speed: float = 1.0,
        params: Optional[Dict[str, Any]] = None
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Synthesize speech using Chatterbox zero-shot TTS.
        
        Args:
            text: Text to synthesize
            language_id: Language code (ISO 639-1 format: es, en, fr, etc.)
            tone_color_embedding: Not used by Chatterbox (ignored)
            audio_prompt_path: Path to reference audio for voice cloning (required)
            speed: Speech rate multiplier (not directly supported, logged as warning)
            params: Chatterbox-specific parameters:
                   - cfg_weight: float (0.0-1.0) - Classifier-free guidance weight
                   - exaggeration: float (0.0-1.0) - Voice characteristic exaggeration
            
        Returns:
            Synthesized audio tensor (torch.Tensor)
            
        Raises:
            ValueError: If audio_prompt_path is not provided
        """
        if audio_prompt_path is None:
            raise ValueError(
                "ChatterboxProvider requires audio_prompt_path for zero-shot cloning. "
                "Provide a reference audio file path."
            )
        
        # Load model if needed
        self._load_model()
        
        # Validate parameters
        validated_params = self.validate_params(params)
        cfg_weight = validated_params["cfg_weight"]
        exaggeration = validated_params["exaggeration"]
        
        # Warn if speed != 1.0 (not directly supported by Chatterbox)
        if speed != 1.0:
            logger.warning(
                f"Chatterbox doesn't support speed parameter directly (speed={speed} ignored). "
                f"Consider post-processing with time-stretching if needed."
            )
        
        # Convert audio_prompt_path to string
        audio_prompt_str = str(audio_prompt_path)
        
        # Track synthesis time
        start_time = time.time()
        
        try:
            logger.info(
                f"Chatterbox synthesis: text='{text[:50]}...', language={language_id}, "
                f"cfg_weight={cfg_weight}, exaggeration={exaggeration}"
            )
            
            # Synthesize with Chatterbox
            wav = self._model.generate(
                text,
                language_id=language_id,
                audio_prompt_path=audio_prompt_str,
                cfg_weight=cfg_weight,
                exaggeration=exaggeration,
            )
            
            # Calculate metrics
            latency = time.time() - start_time
            
            # Convert to numpy for duration calculation
            if isinstance(wav, torch.Tensor):
                audio_np = wav.cpu().numpy()
            else:
                audio_np = wav
            
            audio_duration = len(audio_np) / self.sample_rate
            
            self.metrics.record_synthesis(
                latency_s=latency,
                audio_duration_s=audio_duration,
                text_length=len(text),
                success=True
            )
            
            logger.info(
                f"Chatterbox synthesis: {audio_duration:.2f}s audio in {latency:.2f}s "
                f"(RTF: {latency/audio_duration:.2f}x)"
            )
            
            # Return as numpy array for consistency
            return audio_np if isinstance(audio_np, np.ndarray) else audio_np
            
        except Exception as e:
            self.metrics.record_synthesis(
                latency_s=time.time() - start_time,
                audio_duration_s=0.0,
                text_length=len(text),
                success=False
            )
            logger.error(f"Chatterbox synthesis failed: {str(e)}")
            raise RuntimeError(f"Chatterbox synthesis failed: {str(e)}") from e
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get Chatterbox model information."""
        info = {
            "provider_name": self.name,
            "sample_rate": self.sample_rate,
            "supports_embeddings": self.supports_embeddings,
            "device": self.device,
            "model_loaded": self._model is not None,
            "default_cfg_weight": self.default_cfg_weight,
            "default_exaggeration": self.default_exaggeration,
            "metrics": self.metrics.get_stats()
        }
        
        # Add VRAM usage if on CUDA
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                vram_allocated = torch.cuda.memory_allocated(0) / 1024**2  # MB
                vram_reserved = torch.cuda.memory_reserved(0) / 1024**2  # MB
                info["vram_allocated_mb"] = round(vram_allocated, 2)
                info["vram_reserved_mb"] = round(vram_reserved, 2)
            except Exception as e:
                logger.warning(f"Could not get VRAM info: {e}")
        
        return info
    
    def clear_cache(self) -> None:
        """Clear Chatterbox internal caches."""
        # Chatterbox doesn't have explicit cache clearing
        # Could potentially unload model to free memory
        logger.info("ChatterboxProvider cache cleared (no-op)")
    
    def get_supported_languages(self) -> list[str]:
        """
        Get supported language codes.
        
        Chatterbox supports 100+ languages. Returning common ones here.
        Full list: https://github.com/rsxdalv/chatterbox
        """
        return [
            "es", "en", "fr", "de", "it", "pt", "ru", "zh", "ja", "ko",
            "ar", "hi", "tr", "pl", "nl", "sv", "da", "no", "fi", "cs",
            "el", "he", "th", "vi", "id", "ms", "tl", "uk", "ro", "hu"
        ]
    
    def validate_params(self, params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate Chatterbox-specific parameters.
        
        Args:
            params: Raw parameters
            
        Returns:
            Validated parameters with defaults
            
        Raises:
            ValueError: If parameters are invalid
        """
        if params is None:
            return {
                "cfg_weight": self.default_cfg_weight,
                "exaggeration": self.default_exaggeration
            }
        
        validated = {}
        
        # Validate cfg_weight
        if "cfg_weight" in params:
            cfg = params["cfg_weight"]
            if not isinstance(cfg, (int, float)):
                raise ValueError(f"cfg_weight must be numeric, got {type(cfg)}")
            if not (0.0 <= cfg <= 1.0):
                raise ValueError(f"cfg_weight must be between 0.0 and 1.0, got {cfg}")
            validated["cfg_weight"] = float(cfg)
        else:
            validated["cfg_weight"] = self.default_cfg_weight
        
        # Validate exaggeration
        if "exaggeration" in params:
            exag = params["exaggeration"]
            if not isinstance(exag, (int, float)):
                raise ValueError(f"exaggeration must be numeric, got {type(exag)}")
            if not (0.0 <= exag <= 1.0):
                raise ValueError(f"exaggeration must be between 0.0 and 1.0, got {exag}")
            validated["exaggeration"] = float(exag)
        else:
            validated["exaggeration"] = self.default_exaggeration
        
        # Warn about unsupported parameters
        unsupported = set(params.keys()) - {"cfg_weight", "exaggeration"}
        if unsupported:
            logger.warning(
                f"ChatterboxProvider ignoring unsupported parameters: {unsupported}"
            )
        
        return validated
