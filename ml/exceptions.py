"""
Custom exceptions for VoiceKit.
"""


class VoiceKitError(Exception):
    """Base exception for VoiceKit errors."""
    pass


class InsufficientAudioError(VoiceKitError):
    """Audio has less than the minimum required duration."""
    pass


class LowQualityAudioError(VoiceKitError):
    """Audio quality (SNR) is below the minimum threshold."""
    pass


class AudioValidationError(VoiceKitError):
    """Audio file validation failed."""
    pass


class VoiceNotFoundError(VoiceKitError):
    """Requested voice profile not found."""
    pass


class ModelLoadError(VoiceKitError):
    """Failed to load ML model."""
    pass
