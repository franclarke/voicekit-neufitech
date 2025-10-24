"""
Factory pattern for TTS providers with caching.

This module provides a centralized way to create and cache TTS provider instances,
eliminating code duplication across CLI, API, and services.

Supports TTS providers:
- chatterbox: Chatterbox TTS (zero-shot with audio prompts)
- chatterbox-faster: Chatterbox TTS with CUDA optimizations
"""

from typing import Optional, Dict
import logging

from ..config import VoiceKitConfig, get_config
from .providers.chatterbox_provider import ChatterboxProvider
from .providers.chatterbox_provider_optimized import OptimizedChatterboxProvider

logger = logging.getLogger(__name__)

# Global cache for TTS provider instances
_provider_cache: Dict[str, ChatterboxProvider] = {}


def get_tts_provider(
    provider_name: str = "chatterbox",
    config: Optional[VoiceKitConfig] = None,
    force_new: bool = False,
    **provider_kwargs
) -> ChatterboxProvider:
    """
    Get or create a TTS provider instance with caching.
    
    This factory function creates Chatterbox TTS providers and caches instances
    to avoid reloading heavy models.
    
    Args:
        provider_name: Provider to use ("chatterbox" or "chatterbox-faster")
        config: VoiceKitConfig instance (default: get_config())
        force_new: If True, bypasses cache and creates new instance
        **provider_kwargs: Additional provider-specific parameters
        
    Returns:
        ChatterboxProvider instance
        
    Raises:
        ValueError: If provider_name is not supported
        
    Example:
        >>> # Get Chatterbox standard provider
        >>> provider = get_tts_provider("chatterbox")
        >>> audio = provider.synthesize(text, audio_prompt_path="ref.wav")
        
        >>> # Get Chatterbox faster provider (CUDA optimized)
        >>> provider = get_tts_provider("chatterbox-faster")
        >>> audio = provider.synthesize(text, audio_prompt_path="ref.wav")
    """
    global _provider_cache
    
    # Load config if not provided
    if config is None:
        config = get_config()
    
    # Normalize provider name
    provider_name = provider_name.lower()
    
    # Generate cache key based on provider and config
    cache_key = _generate_provider_cache_key(
        provider_name=provider_name,
        config=config,
        **provider_kwargs
    )
    
    # Return cached instance if available
    if not force_new and cache_key in _provider_cache:
        logger.info(f"Using cached {provider_name} provider (cache_key: {cache_key[:16]}...)")
        return _provider_cache[cache_key]
    
    # Create new provider instance
    logger.info(f"Creating new {provider_name} provider (device: {config.device})")
    
    if provider_name == "chatterbox":
        provider = ChatterboxProvider(
            device=config.device,
            default_cfg_weight=provider_kwargs.get("default_cfg_weight", 0.5),
            default_exaggeration=provider_kwargs.get("default_exaggeration", 0.5),
            use_faster=False,  # Standard version
        )
    elif provider_name == "chatterbox-faster":
        provider = ChatterboxProvider(
            device=config.device,
            default_cfg_weight=provider_kwargs.get("default_cfg_weight", 0.5),
            default_exaggeration=provider_kwargs.get("default_exaggeration", 0.5),
            use_faster=True,  # Faster fork with CUDA optimizations
        )
    elif provider_name == "chatterbox-optimized":
        # Production-optimized provider with advanced caching
        provider = OptimizedChatterboxProvider(
            device=config.device,
            default_cfg_weight=provider_kwargs.get("default_cfg_weight", 0.5),
            default_exaggeration=provider_kwargs.get("default_exaggeration", 0.5),
            enable_caching=provider_kwargs.get("enable_caching", True),
            max_cache_size=provider_kwargs.get("max_cache_size", 100),
            auto_cleanup=provider_kwargs.get("auto_cleanup", True),
        )
    else:
        raise ValueError(
            f"Unknown TTS provider: {provider_name}. "
            f"Supported providers: chatterbox, chatterbox-faster"
        )
    
    # Cache the instance
    _provider_cache[cache_key] = provider
    logger.info(
        f"{provider_name} provider cached (cache_key: {cache_key[:16]}..., "
        f"total cached: {len(_provider_cache)})"
    )
    
    return provider


def clear_provider_cache() -> int:
    """
    Clear all cached TTS provider instances.
    
    This frees memory by removing cached instances. Useful when:
    - Switching between many different providers/configurations
    - Running low on memory
    - Testing/debugging
    
    Returns:
        Number of instances cleared from cache
    """
    global _provider_cache
    count = len(_provider_cache)
    _provider_cache.clear()
    logger.info(f"Cleared {count} TTS provider instances from cache")
    return count


def get_provider_cache_info() -> Dict[str, any]:
    """
    Get information about the current provider cache state.
    
    Returns:
        Dictionary with cache statistics
    """
    return {
        "cached_instances": len(_provider_cache),
        "cache_keys": [key[:16] + "..." for key in _provider_cache.keys()],
        "providers": [p.name for p in _provider_cache.values()],
    }


def _generate_provider_cache_key(
    provider_name: str,
    config: VoiceKitConfig,
    **kwargs
) -> str:
    """
    Generate a unique cache key for a TTS provider configuration.
    
    Args:
        provider_name: Provider name
        config: VoiceKitConfig instance
        **kwargs: Additional provider-specific parameters
        
    Returns:
        Cache key string
    """
    import hashlib
    
    # Base key components
    key_components = [
        provider_name,
        config.device,
    ]
    
    # Add Chatterbox-specific components
    if provider_name in ["chatterbox", "chatterbox-faster"]:
        key_components.extend([
            round(kwargs.get("default_cfg_weight", 0.5), 2),
            round(kwargs.get("default_exaggeration", 0.5), 2),
        ])
    
    # Generate hash
    key_str = str(tuple(key_components))
    return hashlib.sha256(key_str.encode()).hexdigest()
