"""
Factory pattern for TTS engines with caching.

This module provides a centralized way to create and cache TTS engine instances,
eliminating code duplication across CLI, API, and services.
"""

from typing import Optional, Dict
import logging
from pathlib import Path

from ..config import VoiceKitConfig, get_config
from ..voice_cloner import VoiceCloner

logger = logging.getLogger(__name__)

# Global cache for VoiceCloner instances
_cloner_cache: Dict[str, VoiceCloner] = {}


def get_voice_cloner(
    language: Optional[str] = None, config: Optional[VoiceKitConfig] = None, force_new: bool = False
) -> VoiceCloner:
    """
    Get or create a VoiceCloner instance with caching.

    This factory function:
    - Creates VoiceCloner instances using centralized configuration
    - Caches instances to avoid reloading heavy models
    - Provides a single point of initialization across the application

    Args:
        language: Language code for the cloner (default: from config)
        config: VoiceKitConfig instance (default: get_config())
        force_new: If True, bypasses cache and creates new instance

    Returns:
        VoiceCloner instance (cached or new)

    Example:
        >>> from ml.tts.factory import get_voice_cloner
        >>> cloner = get_voice_cloner(language="es-AR")
        >>> embedding = cloner.extract_tone_color(audio, 24000)
    """
    global _cloner_cache

    # Load config if not provided
    if config is None:
        config = get_config()

    # Use default language from config if not specified
    if language is None:
        language = config.default_language

    # Generate cache key based on config parameters
    cache_key = _generate_cache_key(
        checkpoint_path=str(config.checkpoint_path),
        device=config.device,
        language=language,
        enable_watermark=config.enable_watermark,
        default_tau=config.default_tau,
        use_preemphasis=config.use_preemphasis,
        preemphasis_coef=config.preemphasis_coef,
    )

    # Return cached instance if available and not forcing new
    if not force_new and cache_key in _cloner_cache:
        logger.info(f"Using cached VoiceCloner instance (cache_key: {cache_key[:16]}...)")
        return _cloner_cache[cache_key]

    # Create new instance
    logger.info(
        f"Creating new VoiceCloner instance " f"(device: {config.device}, language: {language})"
    )

    cloner = VoiceCloner(
        checkpoint_path=str(config.checkpoint_path),
        device=config.device,
        language=language,
        enable_watermark=config.enable_watermark,
        default_tau=config.default_tau,
        use_preemphasis=config.use_preemphasis,
        preemphasis_coef=config.preemphasis_coef,
    )

    # Cache the instance
    _cloner_cache[cache_key] = cloner
    logger.info(
        f"VoiceCloner cached (cache_key: {cache_key[:16]}..., total cached: {len(_cloner_cache)})"
    )

    return cloner


def clear_cloner_cache() -> int:
    """
    Clear all cached VoiceCloner instances.

    This frees memory by removing cached instances. Useful when:
    - Switching between many different configurations
    - Running low on memory
    - Testing/debugging

    Returns:
        Number of instances cleared from cache
    """
    global _cloner_cache
    count = len(_cloner_cache)
    _cloner_cache.clear()
    logger.info(f"Cleared {count} VoiceCloner instances from cache")
    return count


def get_cache_info() -> Dict[str, any]:
    """
    Get information about the current cache state.

    Returns:
        Dictionary with cache statistics
    """
    return {
        "cached_instances": len(_cloner_cache),
        "cache_keys": [key[:16] + "..." for key in _cloner_cache.keys()],
    }


def _generate_cache_key(
    checkpoint_path: str,
    device: str,
    language: str,
    enable_watermark: bool,
    default_tau: float,
    use_preemphasis: bool,
    preemphasis_coef: float,
) -> str:
    """
    Generate a unique cache key based on VoiceCloner configuration.

    Args:
        checkpoint_path: Path to model checkpoints
        device: Device (cuda/cpu)
        language: Language code
        enable_watermark: Watermark flag
        default_tau: Tone conversion strength
        use_preemphasis: Pre-emphasis flag
        preemphasis_coef: Pre-emphasis coefficient

    Returns:
        Cache key string
    """
    # Use a tuple of immutable values as cache key
    key_components = (
        checkpoint_path,
        device,
        language,
        enable_watermark,
        round(default_tau, 2),  # Round to avoid float precision issues
        use_preemphasis,
        round(preemphasis_coef, 2),
    )

    # Generate hash for compact key
    import hashlib

    key_str = str(key_components)
    return hashlib.sha256(key_str.encode()).hexdigest()
