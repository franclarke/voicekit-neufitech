"""
Base abstraction for TTS engines in VoiceKit.

This module defines the Protocol (interface) that all TTS engines must implement,
allowing VoiceKit to support multiple TTS backends (OpenVoice V2, Coqui, etc.)
following the Dependency Inversion Principle.
"""

from typing import Protocol, Dict, Any, Optional
from pathlib import Path
import numpy as np


class TTSEngine(Protocol):
    """
    Abstract interface for Text-to-Speech engines with voice cloning.
    
    All TTS implementations (OpenVoice V2, Coqui XTTS, etc.) must implement
    this interface to be compatible with VoiceKit.
    """
    
    def extract_tone_color(
        self,
        audio: np.ndarray,
        sample_rate: int = 24000,
        skip_vad: bool = True
    ) -> np.ndarray:
        """
        Extract voice embedding (tone color) from reference audio.
        
        Args:
            audio: Reference audio signal (numpy array, mono, float32)
            sample_rate: Sample rate
            skip_vad: Skip VAD/split processing if audio already preprocessed
            
        Returns:
            Voice embedding vector (shape depends on implementation)
            
        Raises:
            Exception: If extraction fails
        """
        ...
    
    def synthesize(
        self,
        text: str,
        tone_color_embedding: np.ndarray,
        speed: float = 1.0,
        language: Optional[str] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Synthesize speech from text using voice embedding.
        
        Args:
            text: Text to synthesize
            tone_color_embedding: Voice embedding from extract_tone_color()
            speed: Speech rate multiplier (0.5-2.0)
            language: Language code (implementation-specific)
            **kwargs: Additional synthesis parameters
            
        Returns:
            Synthesized audio array (mono, float32)
            
        Raises:
            ValueError: If parameters are invalid
            Exception: If synthesis fails
        """
        ...
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded models and engine configuration.
        
        Returns:
            Dictionary with model/engine information
        """
        ...
    
    def clear_cache(self) -> None:
        """
        Clear any internal caches (embeddings, models, etc.).
        
        Useful for freeing memory after multiple operations.
        """
        ...
