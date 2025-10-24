"""
Base abstraction for TTS providers in VoiceKit.

This module defines the Protocol (interface) that all TTS providers must implement,
allowing VoiceKit to support multiple TTS backends (OpenVoice V2, Chatterbox, etc.)
with a unified API.

Key differences from engine_base.py:
- TTSProvider focuses on zero-shot voice cloning with audio prompts
- Supports both embedding-based (OpenVoice) and prompt-based (Chatterbox) approaches
- Provides model-specific synthesis parameters
"""

from typing import Protocol, Dict, Any, Optional, Union
from pathlib import Path
import numpy as np
import torch


class TTSProvider(Protocol):
    """
    Abstract interface for Text-to-Speech providers with voice cloning.
    
    All TTS implementations must implement this interface to be compatible
    with VoiceKit's multi-provider architecture.
    
    Providers can support two approaches:
    1. Embedding-based: extract_tone_color() + synthesize() with embedding
    2. Prompt-based: synthesize() directly with audio_prompt_path
    """
    
    # Provider metadata
    name: str  # Provider name (e.g., "openvoice", "chatterbox")
    sample_rate: int  # Output sample rate
    supports_embeddings: bool  # True if provider supports pre-computed embeddings
    
    def extract_tone_color(
        self,
        audio: np.ndarray,
        sample_rate: int = 24000,
        skip_vad: bool = True
    ) -> Optional[np.ndarray]:
        """
        Extract voice embedding (tone color) from reference audio.
        
        For embedding-based providers (OpenVoice), this extracts a reusable
        voice embedding. For prompt-based providers (Chatterbox), this may
        return None as they use audio prompts directly.
        
        Args:
            audio: Reference audio signal (numpy array, mono, float32)
            sample_rate: Sample rate
            skip_vad: Skip VAD/split processing if audio already preprocessed
            
        Returns:
            Voice embedding vector or None if provider doesn't support embeddings
            
        Raises:
            Exception: If extraction fails
        """
        ...
    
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
        Synthesize speech from text using voice cloning.
        
        Providers can use either:
        - tone_color_embedding: Pre-computed embedding (OpenVoice)
        - audio_prompt_path: Direct audio prompt (Chatterbox)
        
        Args:
            text: Text to synthesize
            language_id: Language code (provider-specific format)
            tone_color_embedding: Voice embedding from extract_tone_color()
            audio_prompt_path: Path to reference audio for zero-shot cloning
            speed: Speech rate multiplier (0.5-2.0)
            params: Provider-specific synthesis parameters
                    
                    OpenVoice params:
                    - tau: float (0.3-0.7) - Tone conversion strength
                    
                    Chatterbox params:
                    - cfg_weight: float (0.0-1.0) - Classifier-free guidance weight
                    - exaggeration: float (0.0-1.0) - Voice characteristic exaggeration
            
        Returns:
            Synthesized audio array (mono, float32) or torch.Tensor
            
        Raises:
            ValueError: If neither embedding nor audio_prompt_path provided
            ValueError: If parameters are invalid
            Exception: If synthesis fails
        """
        ...
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded models and provider configuration.
        
        Returns:
            Dictionary with model/provider information:
            - name: Provider name
            - sample_rate: Output sample rate
            - device: Device (cuda/cpu)
            - supports_embeddings: bool
            - model_version: Optional model version
            - vram_usage_mb: Optional VRAM usage
        """
        ...
    
    def clear_cache(self) -> None:
        """
        Clear any internal caches (embeddings, models, etc.).
        
        Useful for freeing memory after multiple operations.
        """
        ...
    
    def get_supported_languages(self) -> list[str]:
        """
        Get list of supported language codes.
        
        Returns:
            List of language codes supported by this provider
        """
        ...
    
    def validate_params(self, params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate and normalize provider-specific parameters.
        
        Args:
            params: Raw parameters dictionary
            
        Returns:
            Validated and normalized parameters with defaults
            
        Raises:
            ValueError: If parameters are invalid
        """
        ...


class TTSProviderMetrics:
    """
    Metrics container for TTS provider performance tracking.
    
    Used to collect and report performance metrics across different providers.
    """
    
    def __init__(self):
        self.synthesis_count = 0
        self.total_latency_s = 0.0
        self.total_audio_duration_s = 0.0
        self.total_text_length = 0
        self.errors = 0
        
    def record_synthesis(
        self,
        latency_s: float,
        audio_duration_s: float,
        text_length: int,
        success: bool = True
    ):
        """Record a synthesis operation."""
        self.synthesis_count += 1
        self.total_latency_s += latency_s
        self.total_audio_duration_s += audio_duration_s
        self.total_text_length += text_length
        if not success:
            self.errors += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get aggregated statistics."""
        if self.synthesis_count == 0:
            return {
                "synthesis_count": 0,
                "avg_latency_s": 0.0,
                "avg_rtf": 0.0,
                "error_rate": 0.0
            }
        
        avg_latency = self.total_latency_s / self.synthesis_count
        avg_rtf = (
            self.total_latency_s / self.total_audio_duration_s
            if self.total_audio_duration_s > 0 else 0.0
        )
        
        return {
            "synthesis_count": self.synthesis_count,
            "avg_latency_s": avg_latency,
            "avg_rtf": avg_rtf,  # Real-Time Factor
            "total_audio_duration_s": self.total_audio_duration_s,
            "total_text_length": self.total_text_length,
            "error_rate": self.errors / self.synthesis_count if self.synthesis_count > 0 else 0.0
        }
    
    def reset(self):
        """Reset all metrics."""
        self.__init__()
