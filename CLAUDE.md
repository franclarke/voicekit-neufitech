# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**VoiceKit-NeuFiTech** is a personalized text-to-speech (TTS) system for AAC (Augmentative and Alternative Communication) applications, designed for individuals with ALS or other speech-affecting conditions. The system uses **OpenVoice V2** for zero-shot voice cloning to create personalized voices from minimal audio samples (30-60 seconds minimum).

**Target Platform:** Microsoft Surface tablets with eye-tracking running Windows
**Primary Language:** Spanish (es-AR - Argentine Spanish)
**Core Technology:** OpenVoice V2 (MyShell.ai) with zero-shot voice cloning

## Development Philosophy

This project follows a **minimalist and pragmatic** approach:
- Implement ONLY strictly necessary functionality
- Clean, well-documented code following ML/AI best practices (2025 standards)
- Prioritize simplicity, maintainability, and efficiency over unnecessary complexity
- Validate simple solutions (zero-shot) before adding complexity (adapters/LoRA)

## Project Structure

The project is organized into distinct phases (currently in pre-Phase 1):

```
voicekit/
├── ml/                          # ML module (Phase 1-3)
│   ├── audio_preprocessor.py    # VAD, normalization, validations
│   ├── voice_cloner.py          # OpenVoice V2 wrapper
│   ├── voice_registry.py        # Voice profile CRUD
│   ├── main.py                  # CLI for enrollment + synthesis
│   ├── config.yaml              # Centralized configuration
│   └── tests/                   # Unit tests + audio fixtures
├── backend/                     # REST API (Phase 2+)
│   ├── app.py                   # FastAPI application
│   ├── routers/                 # API endpoints
│   ├── services/                # Business logic
│   └── tests/
├── sdk/                         # Windows SDK (Phase 2+)
│   ├── voicekit/                # Python SDK package
│   ├── examples/
│   └── tests/
├── checkpoints_v2/              # OpenVoice V2 models (gitignored)
├── data/
│   ├── voices/                  # Persisted voice profiles
│   ├── audios_raw/              # Temporary uploads
│   └── packs/                   # Generated Voice Packs
└── docs/
    └── summary.md               # Complete technical specification
```

## Development Phases

### Phase 1 (Current) - MVP Technical Module (~3.5-4 weeks)
**Goal:** CLI module for voice enrollment and synthesis using OpenVoice V2 zero-shot

**Key Modules to Implement:**
1. `audio_preprocessor.py` (~150 lines):
   - Functions: `validate_audio()`, `apply_vad()`, `normalize_loudness()`, `denoise_if_needed()`
   - Pure functions, no unnecessary classes

2. `voice_cloner.py` (~100 lines):
   - Wrapper over OpenVoice V2
   - `extract_tone_color(audio_path) -> embedding`
   - `synthesize(text, embedding, **kwargs) -> audio_array`
   - Lazy loading of models

3. `voice_registry.py` (~80 lines):
   - Minimalist CRUD: `save_voice()`, `load_voice()`, `list_voices()`, `delete_voice()`
   - Filesystem storage (JSON + binary files) - DB migration only if needed in Phase 2+

4. `main.py` (~50 lines):
   - CLI using argparse or typer
   - Commands: `enroll` and `synthesize`

**Total estimated Phase 1:** ~400-500 lines of Python code + configuration

### Phase 2 - Backend + Voice Packs (3 weeks)
Backend API (FastAPI) and portable Voice Packs for offline synthesis on Surface devices

### Phase 3 - Adapters/LoRA (OPTIONAL, 2-4 weeks)
Fine-tuning with LoRA - **ONLY implement if Phase 1-2 don't achieve MOS ≥ 3.5**

### Phase 4 - AAC Integration (3 weeks)
Integration with eye-tracking keyboard and AAC apps

### Phase 5 - Production (2 weeks)
Security, privacy, monitoring, deployment

### Phase 6 - Advanced Features (FUTURE)
Voice conversion, prosody control, multilingual - **ONLY if pilot is successful**

## Technical Stack

### Core Dependencies (Phase 1)
```python
# ML Core
torch>=2.0.0
openvoice>=2.0.0  # Official OpenVoice V2 package

# Audio Processing
librosa>=0.10.0
soundfile>=0.12.0
webrtcvad>=2.0.10      # Voice Activity Detection
pyloudnorm>=0.1.0      # Loudness normalization

# Denoising (conditional)
noisereduce>=3.0.0     # Only if SNR < 15dB

# API (Phase 2+)
fastapi>=0.104.0
uvicorn>=0.24.0
```

### Python Version
Python 3.10+ required

## Common Commands

### Phase 1 Development

**Setup environment:**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

**Download OpenVoice V2 checkpoints:**
```bash
# Follow OpenVoice V2 repo instructions to download pre-trained models
# Place in ./checkpoints_v2/
```

**Run enrollment:**
```bash
python ml/main.py enroll --audio patient1.wav --name "Juan" --lang es-AR
```

**Run synthesis:**
```bash
python ml/main.py synthesize --voice-id <uuid> --text "Hola mundo" --output output.wav
```

**Run tests:**
```bash
pytest ml/tests/ -v
```

**Code quality checks:**
```bash
black ml/
flake8 ml/
mypy ml/
```

## Audio Processing Pipeline

### Input Requirements (Enrollment)
- **Format:** WAV/FLAC preferred (MP3 accepted with conversion)
- **Minimum duration:** 30 seconds of clean audio (recommended: 60-300s)
- **Sample rate:** 16kHz+ (normalized to 24kHz internally)
- **Channels:** Mono preferred (stereo auto-converted)
- **Target SNR:** ≥ 15dB

### Preprocessing Steps
1. **Load & Convert:** Load audio, convert stereo → mono
2. **Resample:** Normalize to 24kHz (OpenVoice V2 standard)
3. **VAD:** Voice Activity Detection (webrtcvad, aggressiveness=2)
4. **SNR Estimation:** Pre-denoise quality check
5. **Denoising:** Conditional (only if SNR < 15dB, prop_decrease=0.5)
6. **Loudness Normalization:** EBU R128 standard, target -23 LUFS
7. **Clip Prevention:** Ensure peak ≤ 0.99 to avoid distortion
8. **Validation:** Duration check, SNR check, format validation

### Synthesis (Zero-Shot)
1. Load tone color embedding from voice profile
2. OpenVoice V2 synthesis: text → mel-spectrogram → tone converter → vocoder → audio
3. Output: 24kHz mono WAV, 16-bit PCM

## Performance Targets

### Phase 1 (Development on GPU)
- TTFT (Time to First Token): < 2 seconds on RTX 3060+
- RTF (Real-Time Factor): < 0.3 for 100-word synthesis
- No optimization required (ONNX/quantization deferred to Phase 2)

### Phase 2+ (Production on Surface)
- TTFT: < 500ms (p50), < 700ms (p95)
- RTF: ≤ 0.5 for 100-word synthesis
- RAM usage: < 1.5GB per synthesis process
- **Required optimizations:**
  - Export models to ONNX
  - INT8 quantization if needed
  - Validate on Surface hardware (Intel i5 8th gen+)

## Quality Metrics

### Acceptance Criteria (Phase 1)
**Functional:**
- ✅ Successful enrollment with ≥3 distinct profiles
- ✅ Intelligible synthesis of test phrases (manual auditory validation)
- ✅ Tone color similarity cosine ≥ 0.85 between original and synthesized

**Performance (GPU development):**
- ✅ TTFT < 2 seconds on RTX 3060+
- ✅ RTF < 0.3 for 100-word synthesis

**Quality:**
- ✅ Subjective MOS ≥ 3.5/5 (internal panel of 3 evaluators)
- ✅ Audio without audible artifacts (clipping, synthetic noise)

**Code:**
- ✅ Test coverage ≥ 70% for critical functions
- ✅ Code passes linters (black, flake8, mypy)
- ✅ Complete inline documentation and README

## Configuration

### config.yaml (Minimalist)
```yaml
# OpenVoice V2 settings
model:
  device: "cuda"  # "cpu" for Surface in Phase 2
  checkpoint_path: "./checkpoints_v2"

audio:
  sample_rate: 24000
  target_lufs: -23.0
  min_snr_db: 15.0
  vad_aggressiveness: 2  # 0-3, 2 = balanced

enrollment:
  min_duration_s: 30.0
  max_duration_s: 600.0  # 10 min (prevent abuse)

synthesis:
  max_text_length: 3000  # characters
  default_speed: 1.0
  chunk_size_ms: 50  # For streaming (Phase 2)
```

## Error Handling

### Custom Exceptions
```python
class VoiceKitError(Exception):
    """Base exception for VoiceKit errors."""

class InsufficientAudioError(VoiceKitError):
    """Audio less than 30s of useful content."""

class LowQualityAudioError(VoiceKitError):
    """SNR below minimum threshold."""
```

## Testing Strategy

### Unit Tests (Essential - pytest)
1. `test_audio_validation()`: Durations, formats, SNR
2. `test_tone_color_extraction()`: Consistent embedding for same audio
3. `test_synthesis_quality()`: Generated audio non-silence, expected duration
4. `test_voice_registry()`: Profile CRUD operations

### Golden Samples (Regression)
- 3-5 reference audios with known embeddings
- Verify synthesis of standard text doesn't degrade (cosine similarity > 0.95)

### Manual Testing (Phase 1)
- MOS evaluation with 3 internal evaluators
- Test phrases in Argentine Spanish covering greetings, basic needs, emergencies

## Code Style Guidelines

- **Functions over classes:** Use pure functions where possible; avoid unnecessary OOP
- **Lazy loading:** Load models only when needed
- **Type hints:** Use type annotations for all public functions
- **Docstrings:** Google-style docstrings for all public functions with Args, Returns, Raises
- **Configuration:** Centralized in config.yaml, not hardcoded
- **Logging:** Use logging module (not print statements)
- **Error messages:** Clear, actionable, in Spanish for user-facing messages

## Important Technical Decisions

### 1. OpenVoice V2 Selection
**Why OpenVoice V2 over alternatives:**
- Zero-shot quality with minimal audio (1-3s theoretical, 30-60s practical)
- Modular architecture (separate TTS base / tone color)
- Portable performance (ONNX exportable, reasonable RTF on CPU)
- MIT license (no restrictions for assistive use)
- Active community and robust documentation

**Alternatives considered but rejected:**
- Coqui XTTS v2: Higher latency
- VITS/VITS2: Requires more training audio
- ElevenLabs API: External dependency, privacy concerns
- TorToiSe: RTF too high for <500ms TTFT

### 2. Zero-shot First, Adapters Later
Phase 3 (LoRA adapters) is **OPTIONAL** - only implement if:
1. Phase 1-2 evaluation shows MOS < 3.5 with zero-shot
2. Users have sufficient audio (5-10 min) AND transcriptions
3. Time/resource budget allows per-user training

### 3. Offline Synthesis on Device
Synthesis happens on Surface device, not in cloud:
- **Privacy:** Synthesized audio never leaves device
- **Latency:** Eliminates network round-trip
- **Reliability:** Works without connectivity (critical for clinical/home environments)
- **Cost:** No cloud inference costs per synthesis

**Trade-off accepted:** Models must be compact (quantization, ONNX); sacrifices some quality for portability

### 4. Python Primary Language
Python for entire stack (backend + initial SDK); C++ only if benchmarks require it
- **Development speed:** 3-5x faster than C++ for prototyping
- **ML ecosystem:** PyTorch, librosa, OpenVoice V2 native in Python
- **Portability:** PyInstaller for Windows packaging
- **Maintainability:** Team more efficient with single language

**Criteria for migrating to C++:** If benchmarks show RTF > 0.5 or TTFT > 500ms unsolvable with Python+ONNX

### 5. Simple Infrastructure
VM + Docker Compose for Phase 5; no K8s/cloud-native in v1
- **Scale:** Pilot <100 users doesn't require complex orchestration
- **Cost:** VM + Nginx + PostgreSQL sufficient
- **Operations:** Simple deployment, less failure surface
- **Time:** VM setup < 1 day; K8s cluster > 1 week

## Security & Privacy (Phase 5+)

**Essential requirements:**
- Explicit consent (checkbox + timestamp)
- On-demand deletion (DELETE endpoint + hard delete)
- Retention policy (12 months default, documented)
- Voice Pack checksums (SHA-256 for integrity)
- TLS encryption in transit
- Encryption at rest for audio/embeddings

## Architecture Notes

### Voice Pack Format (Phase 2+)
```
voice_pack_<voice_id>.vkpack (ZIP file)
├─ manifest.json              # Metadata
├─ tone_embedding.npy         # Tone color embedding (~1KB, float32, shape: [256])
├─ lora_adapter.safetensors   # (Optional Phase 3) LoRA weights
└─ checksum.sha256            # SHA-256 of manifest + embedding
```

### API Design (Phase 2+)
**FastAPI minimalist endpoints:**
- `POST /voices/enroll` - Upload audio files, get voice_id
- `POST /voices/{id}/build-pack` - Build and download Voice Pack
- `GET /voices/{id}` - Get voice profile info
- `DELETE /voices/{id}` - Delete voice (requires confirmation header)
- `GET /health` - Health check

## When NOT to Implement Features

### Do NOT implement until explicitly needed:
- ❌ HTTP API in Phase 1 (CLI is sufficient)
- ❌ Adapters/LoRA in Phase 1-2 (wait for quality evaluation)
- ❌ Streaming audio in Phase 1 (deferred to Phase 2)
- ❌ Multiple simultaneous languages (focus on es-AR)
- ❌ Emotion/prosody control in Phase 1-4 (deferred to Phase 6)
- ❌ Kubernetes/cloud-native deployment (simple VM until proven necessary)
- ❌ Extensive E2E test automation (manual testing sufficient for MVP)

### Implement ONLY when criteria met:
- **Phase 3 (Adapters):** Only if MOS < 3.5 with zero-shot
- **Phase 6 (Advanced):** Only if pilot successful with ≥50 active users
- **C++ migration:** Only if Python+ONNX can't meet performance targets
- **Complex infrastructure:** Only if >500 users or >20 concurrent jobs

## Success Criteria for MVP (Phase 1-4)

**Technical metrics (mandatory):**
- MOS subjective ≥ 3.5/5 (internal panel)
- Tone color similarity (cosine) ≥ 0.80 vs original audio
- TTFT < 500ms (p50) on Surface
- RTF ≤ 0.5 for 100-word synthesis
- Backend uptime ≥ 95% during pilot

**User metrics (pilot):**
- ≥10 active users completing enrollment in first month
- ≥60% of users regularly use personalized voice (vs generic)
- Therapist/caregiver satisfaction ≥ 4/5

**Criteria to STOP development:**
- MOS < 3.0 consistently (fundamental model problem)
- <30% user adoption (preference for generic voice)
- Unsolvable technical issues (latency, crashes)
- Unresolved ethical/legal concerns

## Key Reference Files

- **Complete technical specification:** `docs/summary.md` (detailed 1369-line spec)
- **Project README:** `README.md` (minimal, just project name currently)
- **Configuration example:** See "Configuration" section above

## Next Immediate Steps (Sprint 1 - Week 1)

1. **Setup development environment:**
   - Install Python 3.10+, PyTorch 2.0+, CUDA toolkit (if GPU available)
   - Clone OpenVoice V2 repository and verify installation
   - Download pre-trained checkpoints (~1-2GB)

2. **Initial validation of OpenVoice V2:**
   - Run official repo examples with test audio
   - Verify zero-shot cloning quality with 30s, 60s, 120s audio
   - Measure RTF and TTFT on development hardware

3. **Prepare test data:**
   - Collect/synthesize 5 distinct voice samples (30-120s each)
   - Prepare 20 test phrases in Argentine Spanish (greetings, basic needs)

4. **Implement audio preprocessing pipeline:**
   - `audio_preprocessor.py` with VAD + normalization + validation
   - Unit tests for preprocessing functions
   - Document parameter decisions (VAD aggressiveness, LUFS target)

## Timeline Estimates

- **Phase 1 (MVP module):** 3.5-4 weeks
- **Phase 2 (Backend + Packs):** 3 weeks
- **Phase 3 (Adapters - OPTIONAL):** 2-4 weeks or SKIP
- **Phase 4 (AAC Integration):** 3 weeks
- **Phase 5 (Production):** 2 weeks
- **MVP to production:** 14-18 weeks (~4 months)
