# Módulos - Referencia Técnica

Referencia completa de todos los módulos y archivos del proyecto VoiceKit, con responsabilidades, APIs públicas y dependencias.

---

## Módulos ML Core (`ml/`)

### `ml/audio_preprocessor.py`

**Responsabilidad:** Preprocesamiento de audio para enrollment

| Aspecto | Detalles |
|---------|----------|
| **Líneas de código** | ~490 |
| **Estado** | ✅ Estable (Fase 1) |
| **Dependencias** | librosa, webrtcvad, pyloudnorm, noisereduce, scipy |

**APIs Públicas:**

```python
# Dataclasses
@dataclass
class ProcessedAudio:
    audio: np.ndarray
    sample_rate: int
    duration_s: float
    snr_db: float
    original_path: Path
    warnings: List[str]

@dataclass
class AudioConfig:
    sample_rate: int = 24000
    target_lufs: float = -23.0
    min_snr_db: float = 15.0
    vad_aggressiveness: int = 2
    min_duration_s: float = 30.0
    denoise: bool = True
    # ... (ver código para config completa)

# Funciones principales
def validate_audio(file_path: Path) -> Tuple[np.ndarray, int]
def apply_vad(audio: np.ndarray, sample_rate: int, aggressiveness: int = 2) -> np.ndarray
def estimate_snr(audio: np.ndarray, frame_length: int = 2048) -> float
def normalize_loudness(audio: np.ndarray, sample_rate: int, target_lufs: float = -23.0) -> np.ndarray
def denoise_if_needed(audio, sample_rate, snr_threshold=15.0) -> Tuple[np.ndarray, bool]
def preprocess_audio(file_path: Path, config: AudioConfig) -> ProcessedAudio  # ⭐ Main API
```

**Flujo:**
```
Audio file → validate_audio() → VAD → SNR estimation → denoise → loudness norm → ProcessedAudio
```

---

### `ml/voice_cloner.py`

**Responsabilidad:** Wrapper de OpenVoice V2 + MeloTTS para extracción y síntesis

| Aspecto | Detalles |
|---------|----------|
| **Líneas de código** | ~590 |
| **Estado** | ✅ Estable (Fase 1 + optimizaciones Fase 3) |
| **Dependencias** | openvoice, melo.api, torch, soundfile, numpy |

**APIs Públicas:**

```python
class VoiceCloner:
    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",  # Auto-detecta GPU
        language: str = "es-AR",
        enable_watermark: bool = False,
        default_tau: float = 0.5,  # Tone conversion strength
        use_preemphasis: bool = True  # Fase 3 optimization
    )

    def extract_tone_color(
        audio: np.ndarray,
        sample_rate: int = 24000,
        skip_vad: bool = True
    ) -> torch.Tensor  # Shape: [256, 1]

    def synthesize(
        text: str,
        tone_color_embedding: np.ndarray,
        speed: float = 1.0,
        language: Optional[str] = None,
        tau: Optional[float] = None
    ) -> np.ndarray  # Audio 24kHz mono

    def clear_cache()  # Limpia caché de embeddings
    def get_model_info() -> Dict  # Info de modelos cargados
```

**Optimizaciones implementadas:**
- ✅ Lazy loading de modelos
- ✅ Caché de source embeddings (+30-40% velocidad)
- ✅ Auto-detección GPU/CPU
- ✅ Intelligent audio chunking para audio >60s
- ✅ Pre-emphasis opcional (Fase 3)

---

### `ml/voice_registry.py`

**Responsabilidad:** CRUD de perfiles de voz en filesystem

| Aspecto | Detalles |
|---------|----------|
| **Líneas de código** | ~233 |
| **Estado** | ✅ Estable |
| **Dependencias** | pathlib, json, numpy, torch |

**APIs Públicas:**

```python
class VoiceProfile:
    def __init__(
        voice_id: UUID,
        name: str,
        embedding: np.ndarray,  # Tone color embedding
        language: str = "es-AR",
        duration_s: float = 0.0,
        snr_db: float = 0.0,
        quality_score: float = 0.0,
        created_at: Optional[datetime] = None,
        warnings: Optional[List[str]] = None
    )

    def to_dict() -> Dict  # Para serialización JSON

class VoiceRegistry:
    def __init__(voices_dir: Path)

    def save_voice(profile: VoiceProfile)
    def load_voice(voice_id: UUID) -> VoiceProfile
    def list_voices() -> List[VoiceProfile]
    def delete_voice(voice_id: UUID)
    def voice_exists(voice_id: UUID) -> bool
```

**Estructura de almacenamiento:**
```
data/voices/
└── {voice_id}/
    ├── metadata.json     # Perfil serializado
    └── embedding.pth     # Torch tensor (nuevo formato)
                          # (legacy: embedding.npy soportado)
```

---

### `ml/exceptions.py`

**Responsabilidad:** Excepciones personalizadas del proyecto

| Aspecto | Detalles |
|---------|----------|
| **Líneas de código** | ~30 |
| **Estado** | ✅ Estable |
| **Dependencias** | None |

**Jerarquía de excepciones:**

```python
VoiceKitError(Exception)  # Base
├── InsufficientAudioError  # Audio < 30s
├── LowQualityAudioError    # SNR < umbral
├── AudioValidationError    # Archivo corrupto/inválido
├── ModelLoadError          # Fallo al cargar OpenVoice/MeloTTS
└── VoiceNotFoundError      # Perfil no encontrado en registry
```

---

### `ml/config.py`

**Responsabilidad:** Carga de configuración desde YAML

| Aspecto | Detalles |
|---------|----------|
| **Líneas de código** | ~50 (estimado) |
| **Estado** | ✅ Funcional |
| **Dependencias** | PyYAML, pathlib |

**Uso:**
```python
from ml.config import load_config

config = load_config("ml/config.yaml")
# Returns dict with model, audio, enrollment, synthesis settings
```

---

### `ml/main.py`

**Responsabilidad:** CLI principal (Typer)

| Aspecto | Detalles |
|---------|----------|
| **Líneas de código** | ~200 (estimado) |
| **Estado** | ✅ Funcional |
| **Dependencias** | typer, rich |

**Comandos CLI:**
```bash
voicekit enroll --audio <files> --name <name> --lang <lang>
voicekit synthesize --voice-id <uuid> --text <text> --output <file>
voicekit list
voicekit delete --voice-id <uuid>
```

---

## Módulos Backend (`backend/`)

### `backend/app.py`

**Responsabilidad:** FastAPI application principal

| Aspecto | Detalles |
|---------|----------|
| **Líneas de código** | ~65 |
| **Estado** | ✅ Funcional (Fase 2) |
| **Dependencias** | fastapi, uvicorn |

**Endpoints:**
- `GET /` - Interfaz web (index.html)
- `GET /health` - Health check
- `GET /docs` - OpenAPI docs (auto-generado)

**Routers incluidos:**
- `/api/v1/voices/*` - Endpoints de voces (ver `backend/routers/voice.py`)

---

### `backend/routers/voice.py`

**Responsabilidad:** Endpoints REST para voces

| Aspecto | Detalles |
|---------|----------|
| **Líneas de código** | ~150 (estimado) |
| **Estado** | ✅ Funcional |
| **Dependencias** | fastapi, ml.* |

**Endpoints:**

```python
POST   /api/v1/voices/enroll      # Enrollar voz desde audio
POST   /api/v1/voices/synthesize  # Sintetizar voz
GET    /api/v1/voices             # Listar voces
GET    /api/v1/voices/{id}        # Obtener info de voz
DELETE /api/v1/voices/{id}        # Eliminar voz
GET    /api/v1/system/info        # Info del sistema (device, cache, etc.)
POST   /api/v1/system/clear-cache # Limpiar caché
```

---

### `backend/services/voice_service.py`

**Responsabilidad:** Lógica de negocio para operaciones de voz

| Aspecto | Detalles |
|---------|----------|
| **Líneas de código** | ~100 (estimado) |
| **Estado** | ✅ Funcional |
| **Dependencias** | ml.* |

**APIs:**
```python
class VoiceService:
    def enroll_voice(audio_files, name, language) -> VoiceProfile
    def synthesize_speech(voice_id, text, speed, language) -> np.ndarray
    def get_all_voices() -> List[VoiceProfile]
    def delete_voice(voice_id)
```

---

## Tests (`ml/tests/`, `backend/tests/`)

### `ml/tests/test_preprocessor.py`

**Cobertura:** audio_preprocessor.py
**Tests:** VAD, normalization, denoising, validations

### `ml/tests/test_cloner.py`

**Cobertura:** voice_cloner.py
**Tests:** Tone color extraction, synthesis, caching

### `ml/tests/test_registry.py`

**Cobertura:** voice_registry.py
**Tests:** CRUD operations, serialization

### `backend/tests/test_routers.py`

**Cobertura:** backend/routers/voice.py
**Tests:** API endpoints (enrollment, synthesis, list, delete)

---

## Archivos de Configuración

### `requirements.txt`

**Dependencias principales:**
- **ML Core:** torch, torchaudio, librosa, soundfile, numpy, scipy
- **Audio:** webrtcvad, pyloudnorm, noisereduce
- **OpenVoice:** openvoice (git+https://...), melo
- **API:** fastapi, uvicorn, python-multipart
- **CLI:** typer, rich
- **Config:** PyYAML, python-dotenv
- **Dev:** pytest, pytest-cov, black, flake8, mypy

### `setup.py`

**Configuración del paquete Python:**
- Name: `voicekit-neufitech`
- Version: `0.1.0`
- Entry point: `voicekit` CLI command

### `pytest.ini`

**Configuración de tests:**
- Test paths: `ml/tests`, `backend/tests`
- Markers: `slow`, `integration`, `unit`

---

## Estructura de Directorios

```
voicekit/
├── ml/                          # ⭐ Módulo ML core
│   ├── audio_preprocessor.py   # Preprocesamiento
│   ├── voice_cloner.py         # OpenVoice V2 wrapper
│   ├── voice_registry.py       # CRUD perfiles
│   ├── exceptions.py           # Excepciones
│   ├── config.py               # Config loader
│   ├── main.py                 # CLI
│   ├── __init__.py
│   └── tests/
│       ├── test_preprocessor.py
│       ├── test_cloner.py
│       └── test_registry.py
├── backend/                     # ⭐ API REST
│   ├── app.py                  # FastAPI app
│   ├── routers/
│   │   └── voice.py            # Endpoints
│   ├── services/
│   │   └── voice_service.py    # Business logic
│   ├── static/                 # Web UI
│   │   └── index.html
│   └── tests/
│       └── test_routers.py
├── checkpoints_v2/             # Modelos (gitignored)
├── data/
│   ├── voices/                 # Perfiles persistidos
│   ├── audios_raw/            # Uploads temporales
│   └── audios_synthesized/    # Resultados
├── docs/                       # 📚 Documentación
├── requirements.txt
├── setup.py
├── pytest.ini
├── example_usage.py
├── run_server.py              # FastAPI server launcher
└── README.md
```

---

## Flujo de Datos

### Enrollment

```
1. Usuario → upload audio files
2. backend/routers/voice.py → POST /enroll
3. backend/services/voice_service.py → enroll_voice()
4. ml/audio_preprocessor.py → preprocess_audio()
   └─ VAD + normalización + denoising → ProcessedAudio
5. ml/voice_cloner.py → extract_tone_color()
   └─ OpenVoice V2 → tone embedding [256, 1]
6. ml/voice_registry.py → save_voice()
   └─ Filesystem: metadata.json + embedding.pth
7. ← Response: voice_id, stats
```

### Synthesis

```
1. Usuario → request synthesis
2. backend/routers/voice.py → POST /synthesize
3. backend/services/voice_service.py → synthesize_speech()
4. ml/voice_registry.py → load_voice()
5. ml/voice_cloner.py → synthesize()
   ├─ MeloTTS → base audio
   ├─ ToneColorConverter → apply tone color
   └─ HiFi-GAN vocoder → final audio
6. ← Response: audio WAV file (24kHz mono)
```

---

## Dependencias entre Módulos

```mermaid
graph TD
    A[backend/app.py] --> B[backend/routers/voice.py]
    B --> C[backend/services/voice_service.py]
    C --> D[ml/voice_cloner.py]
    C --> E[ml/voice_registry.py]
    C --> F[ml/audio_preprocessor.py]

    D --> G[OpenVoice V2]
    D --> H[MeloTTS]
    D --> I[ml/exceptions.py]

    F --> I
    E --> I

    style D fill:#4CAF50
    style F fill:#2196F3
    style E fill:#FF9800
```

---

## Módulos Candidatos a Refactoring

| Módulo | Razón | Prioridad | Acción Sugerida |
|--------|-------|-----------|-----------------|
| - | - | - | *(Código actualmente limpio)* |

---

## Métricas de Código

| Métrica | Valor |
|---------|-------|
| **Total líneas Python** | ~1500 (sin tests) |
| **Cobertura tests** | ~70% |
| **Complejidad ciclomática avg** | <10 (bueno) |
| **Módulos** | 10 core + 5 tests |
| **APIs públicas** | ~30 funciones/métodos |

---

## Convenciones de Código

- **Style:** black + flake8 + mypy
- **Docstrings:** Google style
- **Type hints:** Obligatorios en APIs públicas
- **Logging:** `logging` module (no `print`)
- **Error handling:** Exceptions personalizadas

---

*Última actualización: 2025-10-17*
*Para arquitectura completa, ver [architecture.md](architecture.md)*
