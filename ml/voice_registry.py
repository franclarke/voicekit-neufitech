"""
Voice profile registry module.

Provides simple CRUD operations for voice profiles using filesystem storage.
"""

from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
from uuid import UUID, uuid4
import json
import logging

import numpy as np
import torch

from .exceptions import VoiceNotFoundError


logger = logging.getLogger(__name__)


class VoiceProfile:
    """Container for voice profile data."""

    def __init__(
        self,
        voice_id: UUID,
        name: str,
        embedding: np.ndarray,
        language: str = "es-AR",
        duration_s: float = 0.0,
        snr_db: float = 0.0,
        quality_score: float = 0.0,
        created_at: Optional[datetime] = None,
        warnings: Optional[List[str]] = None
    ):
        self.voice_id = voice_id
        self.name = name
        self.embedding = embedding
        self.language = language
        self.duration_s = duration_s
        self.snr_db = snr_db
        self.quality_score = quality_score
        self.created_at = created_at or datetime.now()
        self.warnings = warnings or []

    def to_dict(self) -> Dict:
        """Convert to dictionary (for JSON serialization)."""
        return {
            "voice_id": str(self.voice_id),
            "name": self.name,
            "language": self.language,
            "duration_s": self.duration_s,
            "snr_db": self.snr_db,
            "quality_score": self.quality_score,
            "created_at": self.created_at.isoformat(),
            "warnings": self.warnings
        }


class VoiceRegistry:
    """Manages voice profiles using filesystem storage."""

    def __init__(self, voices_dir: Path):
        """
        Initialize voice registry.

        Args:
            voices_dir: Directory for storing voice profiles
        """
        self.voices_dir = Path(voices_dir)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Voice registry initialized at {self.voices_dir}")

    def _get_voice_dir(self, voice_id: UUID) -> Path:
        """Get directory path for a voice profile."""
        return self.voices_dir / str(voice_id)

    def save_voice(self, profile: VoiceProfile) -> None:
        """
        Save voice profile to disk.

        Embeddings are saved in torch native format (.pth) for:
        - Better precision (no numpy conversion)
        - Faster loading (native torch)
        - Direct compatibility with ToneColorConverter

        Args:
            profile: Voice profile to save
        """
        voice_dir = self._get_voice_dir(profile.voice_id)
        voice_dir.mkdir(parents=True, exist_ok=True)

        # Save metadata as JSON
        metadata_path = voice_dir / "metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(profile.to_dict(), f, indent=2, ensure_ascii=False)

        # Save embedding in torch native format (.pth)
        embedding_path = voice_dir / "embedding.pth"
        embedding_to_save = profile.embedding

        # Convert to torch tensor if numpy
        if isinstance(embedding_to_save, np.ndarray):
            embedding_to_save = torch.from_numpy(embedding_to_save)
        elif hasattr(embedding_to_save, 'cpu'):
            # Already a tensor, move to CPU for serialization
            embedding_to_save = embedding_to_save.cpu()

        torch.save(embedding_to_save, embedding_path)

        # Remove old .npy file if it exists (migration)
        legacy_path = voice_dir / "embedding.npy"
        if legacy_path.exists():
            legacy_path.unlink()
            logger.debug(f"Removed legacy .npy embedding for {profile.voice_id}")

        logger.info(f"Saved voice profile: {profile.name} ({profile.voice_id})")

    def load_voice(self, voice_id: UUID) -> VoiceProfile:
        """
        Load voice profile from disk.

        Supports both legacy (.npy) and new (.pth) formats for backward compatibility.

        Args:
            voice_id: UUID of voice profile

        Returns:
            VoiceProfile object

        Raises:
            VoiceNotFoundError: If voice profile doesn't exist
        """
        voice_dir = self._get_voice_dir(voice_id)

        if not voice_dir.exists():
            raise VoiceNotFoundError(f"Voice profile not found: {voice_id}")

        # Load metadata
        metadata_path = voice_dir / "metadata.json"
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        # Load embedding (backward compatible)
        embedding_pth = voice_dir / "embedding.pth"
        embedding_npy = voice_dir / "embedding.npy"

        if embedding_pth.exists():
            # New format: torch tensor
            # Always load to CPU first (will be moved to GPU when used in VoiceCloner)
            embedding = torch.load(embedding_pth, map_location='cpu', weights_only=True)
            logger.debug(f"Loaded embedding from .pth (torch tensor on CPU)")
        elif embedding_npy.exists():
            # Legacy format: numpy array
            embedding = np.load(embedding_npy)
            logger.debug(f"Loaded embedding from .npy (numpy format)")
        else:
            raise VoiceNotFoundError(f"No embedding file found for voice {voice_id}")

        # Create profile
        profile = VoiceProfile(
            voice_id=UUID(metadata["voice_id"]),
            name=metadata["name"],
            embedding=embedding,
            language=metadata.get("language", "es-AR"),
            duration_s=metadata.get("duration_s", 0.0),
            snr_db=metadata.get("snr_db", 0.0),
            quality_score=metadata.get("quality_score", 0.0),
            created_at=datetime.fromisoformat(metadata["created_at"]),
            warnings=metadata.get("warnings", [])
        )

        logger.info(f"Loaded voice profile: {profile.name} ({profile.voice_id})")
        return profile

    def list_voices(self) -> List[VoiceProfile]:
        """
        List all voice profiles.

        Returns:
            List of VoiceProfile objects
        """
        profiles = []

        for voice_dir in self.voices_dir.iterdir():
            if voice_dir.is_dir():
                try:
                    voice_id = UUID(voice_dir.name)
                    profile = self.load_voice(voice_id)
                    profiles.append(profile)
                except (ValueError, VoiceNotFoundError) as e:
                    logger.warning(f"Skipping invalid voice directory {voice_dir}: {e}")

        logger.info(f"Found {len(profiles)} voice profiles")
        return profiles

    def delete_voice(self, voice_id: UUID) -> None:
        """
        Delete voice profile from disk.

        Args:
            voice_id: UUID of voice profile to delete

        Raises:
            VoiceNotFoundError: If voice profile doesn't exist
        """
        voice_dir = self._get_voice_dir(voice_id)

        if not voice_dir.exists():
            raise VoiceNotFoundError(f"Voice profile not found: {voice_id}")

        # Delete all files in directory
        for file in voice_dir.iterdir():
            file.unlink()

        # Delete directory
        voice_dir.rmdir()

        logger.info(f"Deleted voice profile: {voice_id}")

    def voice_exists(self, voice_id: UUID) -> bool:
        """
        Check if voice profile exists.

        Args:
            voice_id: UUID to check

        Returns:
            True if profile exists
        """
        return self._get_voice_dir(voice_id).exists()
