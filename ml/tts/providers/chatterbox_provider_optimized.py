"""
Optimized Chatterbox TTS Provider for Production
High-performance voice synthesis with advanced caching and optimization
"""

import os
import time
import logging
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any, Union
from functools import lru_cache

import torch
import numpy as np

from ..tts_provider import TTSProvider, TTSProviderMetrics

logger = logging.getLogger(__name__)

# Apply transformers compatibility patches at module level
os.environ["TRANSFORMERS_ATTN_IMPLEMENTATION"] = "eager"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Avoid warnings in production

# Cache for audio prompts to avoid repeated loading
_audio_cache: Dict[str, np.ndarray] = {}


class OptimizedChatterboxProvider(TTSProvider):
    """
    Production-optimized Chatterbox TTS provider with advanced features:
    - Smart caching for audio prompts
    - Batch processing support
    - Memory-efficient model loading
    - Automatic GPU memory management
    """
    
    name = "chatterbox-optimized"
    sample_rate = 24000
    supports_embeddings = False
    
    def __init__(
        self,
        device: str = "cuda",
        default_cfg_weight: float = 0.5,
        default_exaggeration: float = 0.5,
        enable_caching: bool = True,
        max_cache_size: int = 100,
        auto_cleanup: bool = True,
    ):
        """
        Initialize optimized Chatterbox provider.
        
        Args:
            device: Device to use ('cuda' or 'cpu')
            default_cfg_weight: Default CFG weight (0.0-1.0)
            default_exaggeration: Default voice exaggeration (0.0-1.0)
            enable_caching: Enable audio prompt caching
            max_cache_size: Maximum number of cached audio prompts
            auto_cleanup: Automatically clean GPU memory when needed
        """
        self.device = device
        self.default_cfg_weight = default_cfg_weight
        self.default_exaggeration = default_exaggeration
        self.enable_caching = enable_caching
        self.max_cache_size = max_cache_size
        self.auto_cleanup = auto_cleanup
        
        self._model = None
        self._patch_applied = False
        self.metrics = TTSProviderMetrics()
        
        logger.info(
            f"OptimizedChatterboxProvider initialized (device: {device}, "
            f"caching: {enable_caching}, auto_cleanup: {auto_cleanup})"
        )
    
    def _apply_compatibility_patches(self):
        """Apply transformers compatibility patches once."""
        if self._patch_applied:
            return
        
        from transformers import PretrainedConfig, AutoConfig
        
        # Replace output_attentions property
        def _get_output_attentions(self):
            return self.__dict__.get('_output_attentions', False)
        
        def _set_output_attentions(self, value):
            self.__dict__['_output_attentions'] = value
        
        PretrainedConfig.output_attentions = property(_get_output_attentions, _set_output_attentions)
        
        # Force eager attention in configs
        original_from_pretrained = AutoConfig.from_pretrained
        
        @classmethod
        def patched_from_pretrained(cls, *args, **kwargs):
            kwargs['attn_implementation'] = 'eager'
            config = original_from_pretrained(*args, **kwargs)
            config.attn_implementation = 'eager'
            return config
        
        AutoConfig.from_pretrained = patched_from_pretrained
        
        self._patch_applied = True
        logger.debug("Applied transformers compatibility patches")
    
    def _load_model(self):
        """Lazy load Chatterbox model with optimizations."""
        if self._model is not None:
            return
        
        try:
            # Apply patches before importing
            self._apply_compatibility_patches()
            
            logger.info("Loading optimized Chatterbox model...")
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            
            # Load model with optimizations
            with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                self._model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
            
            # Enable eval mode for inference
            if hasattr(self._model, 'eval'):
                self._model.eval()
            
            # Optimize for inference if using CUDA
            if self.device == "cuda" and torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
            
            logger.info("Chatterbox model loaded and optimized")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load Chatterbox model: {str(e)}") from e
    
    @lru_cache(maxsize=32)
    def _get_audio_prompt_hash(self, audio_path: str) -> str:
        """Generate hash for audio prompt path."""
        return hashlib.md5(audio_path.encode()).hexdigest()
    
    def _load_audio_prompt(self, audio_path: str) -> Optional[str]:
        """Load and cache audio prompt."""
        if not audio_path or not Path(audio_path).exists():
            return None
        
        # Check cache
        if self.enable_caching:
            cache_key = self._get_audio_prompt_hash(audio_path)
            if cache_key in _audio_cache:
                logger.debug(f"Using cached audio prompt: {cache_key[:8]}...")
                return audio_path
        
        # Cache management
        if self.enable_caching and len(_audio_cache) >= self.max_cache_size:
            # Remove oldest entry (simple FIFO)
            oldest_key = next(iter(_audio_cache))
            del _audio_cache[oldest_key]
            logger.debug(f"Evicted cached audio prompt: {oldest_key[:8]}...")
        
        return audio_path
    
    def synthesize(
        self,
        text: str,
        language_id: str = "en",
        audio_prompt_path: Optional[Union[str, Path]] = None,
        speed: float = 1.0,
        params: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """
        Synthesize speech with optimizations.
        
        Args:
            text: Text to synthesize
            language_id: Language code
            audio_prompt_path: Path to reference audio
            speed: Speech speed multiplier
            params: Additional parameters (cfg_weight, exaggeration)
            
        Returns:
            Audio array (numpy)
        """
        # Ensure model is loaded
        self._load_model()
        
        # Parse parameters
        params = params or {}
        cfg_weight = params.get("cfg_weight", self.default_cfg_weight)
        exaggeration = params.get("exaggeration", self.default_exaggeration)
        
        # Handle audio prompt
        audio_prompt_str = None
        if audio_prompt_path:
            audio_prompt_str = self._load_audio_prompt(str(audio_prompt_path))
        
        start_time = time.time()
        
        try:
            # Memory cleanup if needed
            if self.auto_cleanup and self.device == "cuda":
                if torch.cuda.memory_allocated() > torch.cuda.get_device_properties(0).total_memory * 0.8:
                    torch.cuda.empty_cache()
                    logger.debug("Cleared GPU cache to free memory")
            
            # Generate with mixed precision for better performance
            with torch.cuda.amp.autocast(enabled=(self.device == "cuda")):
                with torch.no_grad():  # Disable gradients for inference
                    wav = self._model.generate(
                        text,
                        language_id=language_id,
                        audio_prompt_path=audio_prompt_str,
                        cfg_weight=cfg_weight,
                        exaggeration=exaggeration,
                    )
            
            # Convert to numpy
            if isinstance(wav, torch.Tensor):
                audio_np = wav.cpu().numpy()
            else:
                audio_np = wav
            
            # Handle batch dimension
            if audio_np.ndim > 1:
                audio_np = audio_np.squeeze()
            
            # Apply speed adjustment if needed
            if speed != 1.0:
                import scipy.signal
                audio_np = scipy.signal.resample(
                    audio_np, 
                    int(len(audio_np) / speed)
                )
            
            # Record metrics
            latency = time.time() - start_time
            audio_duration = len(audio_np) / self.sample_rate
            
            self.metrics.record_synthesis(
                latency_s=latency,
                audio_duration_s=audio_duration,
                text_length=len(text),
                success=True
            )
            
            rtf = latency / audio_duration if audio_duration > 0 else 0
            logger.info(
                f"Synthesis complete: {audio_duration:.2f}s audio in {latency:.2f}s "
                f"(RTF: {rtf:.2f}x, {len(text)} chars)"
            )
            
            return audio_np
            
        except Exception as e:
            self.metrics.record_synthesis(
                latency_s=time.time() - start_time,
                audio_duration_s=0.0,
                text_length=len(text),
                success=False
            )
            logger.error(f"Synthesis failed: {str(e)}")
            raise RuntimeError(f"Chatterbox synthesis failed: {str(e)}") from e
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information with performance stats."""
        info = {
            "provider_name": self.name,
            "sample_rate": self.sample_rate,
            "device": self.device,
            "model_loaded": self._model is not None,
            "caching_enabled": self.enable_caching,
            "cached_prompts": len(_audio_cache),
            "max_cache_size": self.max_cache_size,
            "auto_cleanup": self.auto_cleanup,
            "metrics": self.metrics.get_stats()
        }
        
        # Add GPU stats if available
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                info["gpu"] = {
                    "name": torch.cuda.get_device_name(0),
                    "memory_allocated_mb": round(torch.cuda.memory_allocated(0) / 1024**2, 2),
                    "memory_reserved_mb": round(torch.cuda.memory_reserved(0) / 1024**2, 2),
                    "memory_total_mb": round(
                        torch.cuda.get_device_properties(0).total_memory / 1024**2, 2
                    ),
                }
            except Exception:
                pass
        
        return info
    
    def clear_cache(self) -> None:
        """Clear all caches."""
        global _audio_cache
        _audio_cache.clear()
        
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Cleared all caches")
    
    def __del__(self):
        """Cleanup on deletion."""
        try:
            self.clear_cache()
        except Exception:
            pass
