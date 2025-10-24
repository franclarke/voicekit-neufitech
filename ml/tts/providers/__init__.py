"""
TTS Provider implementations for VoiceKit.

This package contains the Chatterbox TTS provider implementation
supporting both standard and faster (CUDA-optimized) versions.
"""

from .chatterbox_provider import ChatterboxProvider

__all__ = [
    "ChatterboxProvider",
]
