"""
Voice Registry for managing enrolled voices.

Provides storage and retrieval of voice profiles for Chatterbox TTS.
"""

import json
import logging
from pathlib import Path
from typing import Optional, List
from uuid import UUID
from datetime import datetime
from dataclasses import dataclass, asdict
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VoiceProfile:
    """Voice profile metadata."""
    voice_id: UUID
    name: str
    language: str
    provider: str
    duration_s: float
    snr_db: float
    quality_score: float
    created_at: datetime
    audio: Optional[np.ndarray] = None
    warnings: Optional[List[str]] = None


class VoiceRegistry:
    """
    Registry for managing voice profiles.
    
    Stores voice metadata and provides CRUD operations.
    """
    
    def __init__(self, voices_dir: Path):
        """
        Initialize voice registry.
        
        Args:
            voices_dir: Directory for storing voice profiles
        """
        self.voices_dir = Path(voices_dir)
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"VoiceRegistry initialized (dir: {self.voices_dir})")
    
    def save_voice(self, profile: VoiceProfile) -> None:
        """
        Save voice profile to registry.
        
        Args:
            profile: VoiceProfile to save
        """
        voice_dir = self.voices_dir / str(profile.voice_id)
        voice_dir.mkdir(parents=True, exist_ok=True)
        
        # Save metadata
        metadata = {
            "voice_id": str(profile.voice_id),
            "name": profile.name,
            "language": profile.language,
            "provider": profile.provider,
            "duration_s": profile.duration_s,
            "snr_db": profile.snr_db,
            "quality_score": profile.quality_score,
            "created_at": profile.created_at.isoformat(),
            "warnings": profile.warnings or [],
        }
        
        metadata_path = voice_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Saved voice profile: {profile.voice_id}")
    
    def load_voice(self, voice_id: UUID) -> Optional[VoiceProfile]:
        """
        Load voice profile from registry.
        
        Args:
            voice_id: UUID of voice to load
            
        Returns:
            VoiceProfile or None if not found
        """
        voice_dir = self.voices_dir / str(voice_id)
        metadata_path = voice_dir / "metadata.json"
        
        if not metadata_path.exists():
            return None
        
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        return VoiceProfile(
            voice_id=UUID(metadata["voice_id"]),
            name=metadata["name"],
            language=metadata["language"],
            provider=metadata["provider"],
            duration_s=metadata["duration_s"],
            snr_db=metadata["snr_db"],
            quality_score=metadata["quality_score"],
            created_at=datetime.fromisoformat(metadata["created_at"]),
            warnings=metadata.get("warnings", []),
        )
    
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
                    if profile:
                        profiles.append(profile)
                except (ValueError, FileNotFoundError):
                    continue
        
        return profiles
    
    def delete_voice(self, voice_id: UUID) -> bool:
        """
        Delete voice profile.
        
        Args:
            voice_id: UUID of voice to delete
            
        Returns:
            True if deleted, False if not found
        """
        voice_dir = self.voices_dir / str(voice_id)
        
        if not voice_dir.exists():
            return False
        
        # Delete all files in voice directory
        import shutil
        shutil.rmtree(voice_dir)
        logger.info(f"Deleted voice profile: {voice_id}")
        
        return True
