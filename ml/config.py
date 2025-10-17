"""
Centralized configuration management for VoiceKit.

This module provides a singleton configuration object that loads settings
from config.yaml and environment variables, eliminating duplicated config
loading code across modules.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import os
import logging

import yaml


logger = logging.getLogger(__name__)


class VoiceKitConfig:
    """
    Centralized configuration manager for VoiceKit.

    Loads configuration from YAML file with environment variable overrides.
    Implements singleton pattern to avoid reloading config multiple times.
    """

    _instance: Optional["VoiceKitConfig"] = None
    _config: Dict[str, Any] = {}
    _loaded: bool = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(self, config_path: Optional[Path] = None) -> None:
        """
        Load configuration from YAML file.

        Args:
            config_path: Path to config file (default: ml/config.yaml)

        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config file is invalid
        """
        if self._loaded and config_path is None:
            # Already loaded with default path, skip
            return

        if config_path is None:
            # Try multiple default locations
            possible_paths = [
                Path("ml/config.yaml"),
                Path("config.yaml"),
                Path(__file__).parent / "config.yaml",
            ]

            for path in possible_paths:
                if path.exists():
                    config_path = path
                    break

            if config_path is None:
                raise FileNotFoundError(f"Config file not found in any of: {possible_paths}")

        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f)

            # Apply environment variable overrides
            self._apply_env_overrides()

            self._loaded = True
            logger.info(f"Configuration loaded from {config_path}")

        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in config file: {e}")
        except Exception as e:
            raise ValueError(f"Failed to load config: {e}")

    def _apply_env_overrides(self) -> None:
        """Apply environment variable overrides to config."""
        # Device override
        if "VOICEKIT_DEVICE" in os.environ:
            self._config.setdefault("model", {})["device"] = os.environ["VOICEKIT_DEVICE"]

        # Checkpoint path override
        if "VOICEKIT_CHECKPOINTS" in os.environ:
            self._config.setdefault("paths", {})["checkpoints_dir"] = os.environ[
                "VOICEKIT_CHECKPOINTS"
            ]

        # Voices directory override
        if "VOICEKIT_VOICES_DIR" in os.environ:
            self._config.setdefault("paths", {})["voices_dir"] = os.environ["VOICEKIT_VOICES_DIR"]

        # Log level override
        if "VOICEKIT_LOG_LEVEL" in os.environ:
            self._config.setdefault("logging", {})["level"] = os.environ["VOICEKIT_LOG_LEVEL"]

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-separated path.

        Args:
            key_path: Dot-separated path (e.g., "model.device")
            default: Default value if key not found

        Returns:
            Configuration value

        Example:
            >>> config = VoiceKitConfig()
            >>> config.load()
            >>> device = config.get("model.device", "cpu")
        """
        if not self._loaded:
            self.load()

        keys = key_path.split(".")
        value = self._config

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default

        return value

    @property
    def raw(self) -> Dict[str, Any]:
        """Get raw configuration dictionary."""
        if not self._loaded:
            self.load()
        return self._config

    @property
    def device(self) -> str:
        """Get model device (cuda/cpu)."""
        return self.get("model.device", "cpu")

    @property
    def checkpoint_path(self) -> Path:
        """Get checkpoint directory path."""
        return Path(self.get("paths.checkpoints_dir", "./checkpoints_v2"))

    @property
    def voices_dir(self) -> Path:
        """Get voices directory path."""
        return Path(self.get("paths.voices_dir", "./data/voices"))

    @property
    def sample_rate(self) -> int:
        """Get target sample rate."""
        return int(self.get("audio.sample_rate", 24000))

    @property
    def target_lufs(self) -> float:
        """Get target loudness (LUFS)."""
        return float(self.get("audio.target_lufs", -23.0))

    @property
    def min_snr_db(self) -> float:
        """Get minimum SNR threshold."""
        return float(self.get("audio.min_snr_db", 15.0))

    @property
    def vad_aggressiveness(self) -> int:
        """Get VAD aggressiveness level."""
        return int(self.get("audio.vad_aggressiveness", 2))

    @property
    def min_duration_s(self) -> float:
        """Get minimum enrollment duration."""
        return float(self.get("enrollment.min_duration_s", 30.0))

    @property
    def denoise_enabled(self) -> bool:
        """Check if denoising is enabled."""
        return bool(self.get("preprocessing.denoise_enabled", True))

    @property
    def denoise_prop_decrease(self) -> float:
        """Get base noise reduction strength."""
        return float(self.get("preprocessing.denoise_prop_decrease", 0.5))

    @property
    def default_tau(self) -> float:
        """Get default tone conversion strength."""
        return float(self.get("synthesis.tau", 0.5))

    @property
    def enable_watermark(self) -> bool:
        """Check if audio watermarking is enabled."""
        return bool(self.get("synthesis.enable_watermark", False))

    @property
    def use_preemphasis(self) -> bool:
        """Check if pre-emphasis is enabled for embedding extraction."""
        return bool(self.get("preprocessing.embedding_extraction.use_preemphasis", True))

    @property
    def preemphasis_coef(self) -> float:
        """Get pre-emphasis coefficient."""
        return float(self.get("preprocessing.embedding_extraction.preemphasis_coef", 0.97))

    @property
    def se_extractor_model(self) -> str:
        """Get SE extractor model path."""
        return str(self.get("paths.se_extractor_model", "checkpoints_v2/base_speakers/ses"))

    @property
    def language_map(self) -> Dict[str, str]:
        """
        Get language code mapping (ISO -> MeloTTS).

        Returns:
            Dict mapping ISO language codes to MeloTTS codes
        """
        supported = self.get("languages.supported", [])
        return {lang["code"]: lang["melo_code"] for lang in supported}

    @property
    def default_language(self) -> str:
        """Get default language code."""
        supported = self.get("languages.supported", [])
        for lang in supported:
            if lang.get("default", False):
                return lang["code"]
        return "es-AR"  # Fallback

    def reload(self, config_path: Optional[Path] = None) -> None:
        """Force reload configuration from file."""
        self._loaded = False
        self.load(config_path)


def get_config() -> VoiceKitConfig:
    """
    Get the global VoiceKitConfig instance.

    Returns:
        Singleton VoiceKitConfig instance

    Example:
        >>> from ml.config import get_config
        >>> config = get_config()
        >>> device = config.device
    """
    return VoiceKitConfig()
