"""
VoiceKit CLI - Main entry point for voice enrollment and synthesis.

Usage:
    python main.py enroll --audio patient1.wav --name "Juan"
    python main.py synthesize --voice-id <uuid> --text "Hola mundo" --output output.wav
    python main.py list
"""

from pathlib import Path
from typing import List, Optional
from uuid import UUID, uuid4
import logging
import sys

import typer
from rich.console import Console
from rich.table import Table
import soundfile as sf

from .audio_preprocessor import preprocess_audio, AudioConfig
from .voice_registry import VoiceRegistry, VoiceProfile
from .exceptions import VoiceKitError
from .config import get_config
from .tts import get_voice_cloner


# Initialize CLI app and console
app = typer.Typer(help="VoiceKit - Personalized Voice Cloning System")
console = Console()


def setup_logging(level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler("voicekit.log"), logging.StreamHandler()],
    )


@app.command()
def enroll(
    audio: List[Path] = typer.Option(..., "--audio", "-a", help="Audio file(s) for enrollment"),
    name: str = typer.Option(..., "--name", "-n", help="Name for the voice profile"),
    language: str = typer.Option("es-AR", "--lang", "-l", help="Language code"),
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Config file path"),
):
    """
    Enroll a new voice from audio file(s).

    Creates a voice profile from provided audio samples.
    """
    setup_logging()

    # Load configuration
    config = get_config()
    if config_path is not None:
        config.reload(config_path)

    try:
        console.print(f"\n[bold cyan]Enrolling voice: {name}[/bold cyan]\n")

        # Initialize components using centralized config
        audio_config = AudioConfig(
            sample_rate=config.sample_rate,
            target_lufs=config.target_lufs,
            min_snr_db=config.min_snr_db,
            vad_aggressiveness=config.vad_aggressiveness,
            min_duration_s=config.min_duration_s,
            denoise=config.denoise_enabled,
            denoise_prop_decrease=config.denoise_prop_decrease,
        )

        # Use factory to get/create VoiceCloner instance
        cloner = get_voice_cloner(language=language, config=config)

        registry = VoiceRegistry(config.voices_dir)

        # Process audio files
        processed_audios = []
        total_duration = 0.0

        for i, audio_file in enumerate(audio, 1):
            console.print(f"Processing file {i}/{len(audio)}: {audio_file.name}")
            processed = preprocess_audio(audio_file, audio_config)
            processed_audios.append(processed)
            total_duration += processed.duration_s

            # Display warnings
            for warning in processed.warnings:
                console.print(f"  [yellow]⚠ {warning}[/yellow]")

            console.print(
                f"  [green]✓ {processed.duration_s:.1f}s útiles, SNR: {processed.snr_db:.1f} dB[/green]"
            )

        # Concatenate all processed audio
        import numpy as np

        combined_audio = np.concatenate([p.audio for p in processed_audios])

        # Extract tone color embedding
        console.print("\n[cyan]Extracting tone color embedding...[/cyan]")
        embedding = cloner.extract_tone_color(combined_audio, audio_config.sample_rate)

        # Calculate quality score (simple heuristic)
        avg_snr = sum(p.snr_db for p in processed_audios) / len(processed_audios)
        quality_score = min(10.0, (avg_snr / 20.0) * 10)

        # Create and save voice profile
        voice_id = uuid4()
        profile = VoiceProfile(
            voice_id=voice_id,
            name=name,
            embedding=embedding,
            language=language,
            duration_s=total_duration,
            snr_db=avg_snr,
            quality_score=quality_score,
        )

        registry.save_voice(profile)

        # Display results
        console.print("\n[bold green]✓ Enrollment successful![/bold green]\n")
        console.print(f"Voice ID: [cyan]{voice_id}[/cyan]")
        console.print(f"Total audio: [cyan]{total_duration:.1f}s[/cyan]")
        console.print(f"Average SNR: [cyan]{avg_snr:.1f} dB[/cyan]")
        console.print(f"Quality score: [cyan]{quality_score:.1f}/10[/cyan]\n")

    except VoiceKitError as e:
        console.print(f"\n[red]✗ Error: {e}[/red]\n")
        sys.exit(1)


@app.command()
def synthesize(
    voice_id: str = typer.Option(..., "--voice-id", "-v", help="Voice profile UUID"),
    text: str = typer.Option(..., "--text", "-t", help="Text to synthesize"),
    output: Path = typer.Option("output.wav", "--output", "-o", help="Output audio file"),
    speed: float = typer.Option(1.0, "--speed", "-s", help="Speech rate (0.5-2.0)"),
    tau: Optional[float] = typer.Option(
        None, "--tau", help="Tone conversion strength (0.3-0.7, default from config)"
    ),
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Config file path"),
):
    """
    Synthesize speech from text using a voice profile.
    """
    setup_logging()

    # Load configuration
    config = get_config()
    if config_path is not None:
        config.reload(config_path)

    try:
        console.print(f"\n[bold cyan]Synthesizing speech...[/bold cyan]\n")

        # Initialize components using centralized config
        registry = VoiceRegistry(config.voices_dir)

        # Load voice profile
        profile = registry.load_voice(UUID(voice_id))
        console.print(f"Voice: [cyan]{profile.name}[/cyan]")
        console.print(f"Language: [cyan]{profile.language}[/cyan]")

        # Get cloner instance (cached) for the profile's language
        cloner = get_voice_cloner(language=profile.language, config=config)

        # Synthesize
        console.print(f'\nSynthesizing: [italic]"{text}"[/italic]')
        if tau is not None:
            console.print(f"Using tau={tau:.2f} (tone conversion strength)")

        audio = cloner.synthesize(
            text=text,
            tone_color_embedding=profile.embedding,
            speed=speed,
            language=profile.language,
            tau=tau,  # Will use config default if None
        )

        # Save audio
        sf.write(output, audio, config.sample_rate)

        console.print(f"\n[bold green]✓ Synthesis complete![/bold green]")
        console.print(f"Output saved to: [cyan]{output}[/cyan]\n")

    except VoiceKitError as e:
        console.print(f"\n[red]✗ Error: {e}[/red]\n")
        sys.exit(1)


@app.command()
def list(
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Config file path")
):
    """
    List all enrolled voice profiles.
    """
    setup_logging()

    # Load configuration
    config = get_config()
    if config_path is not None:
        config.reload(config_path)

    try:
        registry = VoiceRegistry(config.voices_dir)
        profiles = registry.list_voices()

        if not profiles:
            console.print("\n[yellow]No voice profiles found.[/yellow]\n")
            return

        # Create table
        table = Table(title="Voice Profiles")
        table.add_column("Voice ID", style="cyan")
        table.add_column("Name", style="green")
        table.add_column("Language")
        table.add_column("Duration", justify="right")
        table.add_column("SNR (dB)", justify="right")
        table.add_column("Quality", justify="right")

        for profile in profiles:
            table.add_row(
                str(profile.voice_id)[:8] + "...",
                profile.name,
                profile.language,
                f"{profile.duration_s:.1f}s",
                f"{profile.snr_db:.1f}",
                f"{profile.quality_score:.1f}/10",
            )

        console.print()
        console.print(table)
        console.print()

    except VoiceKitError as e:
        console.print(f"\n[red]✗ Error: {e}[/red]\n")
        sys.exit(1)


if __name__ == "__main__":
    app()
