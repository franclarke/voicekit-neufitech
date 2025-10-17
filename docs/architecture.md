# Architecture - VoiceKit

Arquitectura técnica del sistema VoiceKit: componentes, flujo de datos y decisiones de diseño.

---

## Visión General

VoiceKit es un sistema modular de síntesis de voz personalizada basado en OpenVoice V2, diseñado para aplicaciones AAC (Comunicación Aumentativa y Alternativa).

### Principios de Diseño

1. **Modularidad**: Componentes independientes con interfaces bien definidas
2. **Funciones sobre clases**: Preferencia por funciones puras donde sea posible
3. **Lazy loading**: Cargar modelos solo cuando se necesitan
4. **Configuración centralizada**: YAML como única fuente de verdad
5. **Privacy-first**: Síntesis offline en dispositivo, no en cloud

---

## Diagrama de Arquitectura General

```mermaid
graph TB
    subgraph "User Interface Layer"
        CLI[CLI - main.py<br/>typer]
        API[REST API - FastAPI<br/>Phase 2+]
        UI[Web UI<br/>Phase 2+]
    end

    subgraph "Business Logic Layer"
        PREP[Audio Preprocessor<br/>audio_preprocessor.py]
        CLONER[Voice Cloner<br/>voice_cloner.py]
        REG[Voice Registry<br/>voice_registry.py]
    end

    subgraph "ML Models Layer"
        MELO[MeloTTS<br/>Base TTS]
        CONV[Tone Color Converter<br/>OpenVoice V2]
    end

    subgraph "Storage Layer"
        FS[(Filesystem<br/>data/voices/)]
        CACHE[(Embedding Cache<br/>in-memory)]
    end

    CLI --> PREP
    CLI --> CLONER
    CLI --> REG
    API --> PREP
    API --> CLONER
    API --> REG
    UI --> API

    PREP --> CLONER
    CLONER --> MELO
    CLONER --> CONV
    CLONER --> CACHE
    REG --> FS

    style CLI fill:#e1f5ff
    style API fill:#e1f5ff
    style UI fill:#e1f5ff
    style PREP fill:#fff4e1
    style CLONER fill:#fff4e1
    style REG fill:#fff4e1
    style MELO fill:#ffe1e1
    style CONV fill:#ffe1e1
    style FS fill:#e1ffe1
    style CACHE fill:#e1ffe1
```

---

## Flujo de Datos - Enrollment

```mermaid
sequenceDiagram
    participant User
    participant CLI
    participant AudioPreprocessor
    participant VoiceCloner
    participant OpenVoice
    participant VoiceRegistry
    participant FileSystem

    User->>CLI: enroll --audio voz.wav --name "Usuario"
    CLI->>AudioPreprocessor: preprocess_audio(voz.wav, config)

    AudioPreprocessor->>AudioPreprocessor: validate_audio()
    AudioPreprocessor->>AudioPreprocessor: apply_vad()
    AudioPreprocessor->>AudioPreprocessor: estimate_snr()
    alt SNR < 15dB
        AudioPreprocessor->>AudioPreprocessor: denoise_if_needed()
    end
    AudioPreprocessor->>AudioPreprocessor: normalize_loudness()
    AudioPreprocessor-->>CLI: ProcessedAudio(audio, metadata)

    CLI->>VoiceCloner: extract_tone_color(audio, sr)
    VoiceCloner->>VoiceCloner: _ensure_models_loaded()
    VoiceCloner->>OpenVoice: tone_color_converter.extract_se(audio)
    OpenVoice-->>VoiceCloner: tone_embedding [256,1]
    VoiceCloner-->>CLI: tone_embedding

    CLI->>VoiceRegistry: save_voice(VoiceProfile)
    VoiceRegistry->>FileSystem: mkdir data/voices/{voice_id}/
    VoiceRegistry->>FileSystem: write metadata.json
    VoiceRegistry->>FileSystem: write embedding.npy
    VoiceRegistry-->>CLI: success

    CLI-->>User: ✓ Voice enrolled: {voice_id}
```

---

## Flujo de Datos - Synthesis

```mermaid
sequenceDiagram
    participant User
    participant CLI
    participant VoiceRegistry
    participant VoiceCloner
    participant MeloTTS
    participant ToneConverter
    participant FileSystem

    User->>CLI: synthesize --voice-id {id} --text "Hola"
    CLI->>VoiceRegistry: load_voice(voice_id)
    VoiceRegistry->>FileSystem: read metadata.json
    VoiceRegistry->>FileSystem: read embedding.npy
    VoiceRegistry-->>CLI: VoiceProfile(embedding, metadata)

    CLI->>VoiceCloner: synthesize(text, embedding, speed, lang)
    VoiceCloner->>VoiceCloner: _ensure_models_loaded()

    VoiceCloner->>MeloTTS: tts(text, language, speed)
    MeloTTS-->>VoiceCloner: source_audio [24kHz]

    VoiceCloner->>VoiceCloner: extract_tone_color(source_audio)
    Note over VoiceCloner: Check cache first
    alt Cache hit
        VoiceCloner->>VoiceCloner: get from cache
    else Cache miss
        VoiceCloner->>ToneConverter: extract_se(source_audio)
        ToneConverter-->>VoiceCloner: source_embedding
        VoiceCloner->>VoiceCloner: store in cache
    end

    VoiceCloner->>ToneConverter: convert(source_audio, source_emb, target_emb)
    ToneConverter-->>VoiceCloner: converted_audio [24kHz]
    VoiceCloner-->>CLI: audio_array

    CLI->>FileSystem: write output.wav
    CLI-->>User: ✓ Audio saved: output.wav
```

---

## Arquitectura de Módulos

### Core ML Modules (`ml/`)

```mermaid
graph LR
    subgraph "ml/"
        MAIN[main.py<br/>CLI Entry Point]
        PREP[audio_preprocessor.py<br/>490 lines]
        CLONER[voice_cloner.py<br/>597 lines]
        REG[voice_registry.py<br/>195 lines]
        EXC[exceptions.py<br/>50 lines]
        CFG[config.py<br/>30 lines]
    end

    MAIN --> PREP
    MAIN --> CLONER
    MAIN --> REG
    PREP --> EXC
    CLONER --> EXC
    CLONER --> PREP
    REG --> EXC
    MAIN --> CFG

    style MAIN fill:#4CAF50
    style PREP fill:#2196F3
    style CLONER fill:#2196F3
    style REG fill:#2196F3
    style EXC fill:#FF9800
    style CFG fill:#9C27B0
```

#### Responsabilidades de Módulos

| Módulo | Responsabilidad | Dependencias | Estado |
|--------|-----------------|--------------|--------|
| **audio_preprocessor.py** | Pipeline de preprocesamiento: VAD, normalization, denoising, validation | librosa, webrtcvad, pyloudnorm, noisereduce | ✅ Estable |
| **voice_cloner.py** | Wrapper sobre OpenVoice V2: extraction de embeddings, síntesis | openvoice, melo, torch | ✅ Estable |
| **voice_registry.py** | CRUD de perfiles de voz en filesystem | pathlib, json, numpy | ✅ Estable |
| **exceptions.py** | Excepciones personalizadas | - | ✅ Estable |
| **config.py** | Carga de configuración desde YAML | yaml | ✅ Estable |
| **main.py** | CLI (enrollment, synthesize, list, delete) | typer, rich | ✅ Estable |

---

### Backend API (`backend/`) - Phase 2+

```mermaid
graph TB
    subgraph "backend/"
        APP[app.py<br/>FastAPI Application]

        subgraph "routers/"
            V[voices.py<br/>Voice endpoints]
            S[system.py<br/>System endpoints]
        end

        subgraph "services/"
            VS[voice_service.py<br/>Business logic]
        end
    end

    APP --> V
    APP --> S
    V --> VS
    S --> VS
    VS --> ML[ml/ modules]

    style APP fill:#00BCD4
    style V fill:#4CAF50
    style S fill:#4CAF50
    style VS fill:#FF9800
    style ML fill:#9C27B0
```

**Endpoints planificados (Phase 2):**

| Endpoint | Método | Responsabilidad |
|----------|--------|-----------------|
| `POST /api/v1/voices/enroll` | POST | Upload audio, enrollment |
| `POST /api/v1/voices/synthesize` | POST | Síntesis de voz |
| `GET /api/v1/voices` | GET | Listar voces |
| `GET /api/v1/voices/{id}` | GET | Info de voz |
| `DELETE /api/v1/voices/{id}` | DELETE | Eliminar voz |
| `POST /api/v1/voices/{id}/build-pack` | POST | Exportar Voice Pack |
| `GET /api/v1/system/info` | GET | Info del sistema |
| `POST /api/v1/system/clear-cache` | POST | Limpiar caché |
| `GET /health` | GET | Health check |

---

## Modelo de Datos

### VoiceProfile (Dataclass)

```python
@dataclass
class VoiceProfile:
    voice_id: UUID
    name: str
    language: str
    created_at: datetime
    audio_duration_s: float
    snr_db: float
    sample_rate: int
    embedding: np.ndarray  # Shape: [256, 1], dtype: float32
```

### Storage en Filesystem

```
data/voices/{voice_id}/
├── metadata.json         # JSON serialization de VoiceProfile (sin embedding)
└── embedding.npy         # NumPy binary de embedding
```

**metadata.json:**
```json
{
  "voice_id": "a3f2e8d4-7c1b-4a5e-9f2d-8e3c1a4b7d9f",
  "name": "Usuario 1",
  "language": "es",
  "created_at": "2025-10-17T14:32:15.123456",
  "audio_duration_s": 82.1,
  "snr_db": 18.2,
  "sample_rate": 24000
}
```

**embedding.npy:**
- Formato: NumPy array (float32)
- Shape: `[256, 1]`
- Tamaño: ~1KB

---

## Pipeline de Procesamiento de Audio

### Enrollment Pipeline

```mermaid
flowchart TD
    A[Audio Input<br/>WAV/MP3/FLAC] --> B[Load & Convert<br/>librosa.load]
    B --> C[Resample to 24kHz<br/>librosa.resample]
    C --> D[Convert to Mono<br/>if stereo]
    D --> E[VAD - Voice Activity Detection<br/>webrtcvad]
    E --> F{Duration<br/>>30s?}
    F -->|No| ERR1[InsufficientAudioError]
    F -->|Yes| G[Estimate SNR<br/>WADA method]
    G --> H{SNR<br/>>15dB?}
    H -->|No, <10dB| ERR2[LowQualityAudioError]
    H -->|10-15dB| I[Apply Denoising<br/>noisereduce]
    H -->|>15dB| J[Normalize Loudness<br/>-23 LUFS]
    I --> J
    J --> K[Clip Prevention<br/>peak ≤ 0.99]
    K --> L[Extract Tone Color<br/>OpenVoice V2]
    L --> M[Save to Registry<br/>metadata.json + embedding.npy]
    M --> N[✓ Enrollment Complete]

    style A fill:#e1f5ff
    style N fill:#c8e6c9
    style ERR1 fill:#ffcdd2
    style ERR2 fill:#ffcdd2
```

### Synthesis Pipeline

```mermaid
flowchart TD
    A[Text Input<br/>"Hola mundo"] --> B[Load Voice Profile<br/>embedding + metadata]
    B --> C{Models<br/>loaded?}
    C -->|No| D[Load MeloTTS<br/>+ ToneConverter]
    C -->|Yes| E
    D --> E[MeloTTS Base Synthesis<br/>text → audio]
    E --> F[Extract Source Embedding<br/>from base audio]
    F --> G{Cache<br/>hit?}
    G -->|Yes| H[Get from Cache]
    G -->|No| I[Extract + Cache]
    H --> J
    I --> J[Tone Color Conversion<br/>source → target]
    J --> K[Post-processing<br/>speed adjustment]
    K --> L[Save Audio<br/>24kHz WAV]
    L --> M[✓ Synthesis Complete]

    style A fill:#e1f5ff
    style M fill:#c8e6c9
```

---

## Decisiones Arquitectónicas Clave

### 1. Filesystem Storage vs Database

**Decisión:** Filesystem (JSON + NumPy binary)

**Razones:**
- ✅ Simplicidad: No requiere PostgreSQL/MySQL para MVP
- ✅ Portabilidad: Fácil backup/migración (copiar directorio)
- ✅ Performance: Acceso directo a embeddings sin serialización extra
- ⚠️ Trade-off: No soporta búsqueda compleja ni concurrencia alta

**Migración futura:** DB si >500 voces o necesidad de búsqueda avanzada

---

### 2. Lazy Loading de Modelos

**Decisión:** Modelos se cargan al primer uso, no al inicializar

**Razones:**
- ✅ Startup rápido del CLI (<1s vs ~5s)
- ✅ Menor uso de RAM si solo se hacen consultas (sin síntesis)
- ⚠️ Trade-off: Primera síntesis tiene latencia adicional (~2-3s)

**Código:**
```python
class VoiceCloner:
    def __init__(self):
        self.tts_model = None  # Lazy load
        self.tone_converter = None

    def _ensure_models_loaded(self):
        if self.tts_model is None:
            self.tts_model = MeloTTS(...)  # Cargar aquí
```

---

### 3. Embedding Cache In-Memory

**Decisión:** Cachear source embeddings de MeloTTS en RAM

**Razones:**
- ✅ Síntesis 15-20% más rápida en llamadas subsecuentes
- ✅ Reduce carga computacional en GPU/CPU
- ⚠️ Trade-off: ~100-200MB RAM adicional por voz

**Implementación:**
```python
self._source_embedding_cache: Dict[str, torch.Tensor] = {}
```

**Cuándo limpiar:** `POST /api/v1/system/clear-cache` o al cambiar de voz

---

### 4. Pure Functions over Classes

**Decisión:** Extraer métodos que no necesitan estado de clase

**Razones:**
- ✅ Mejor testabilidad (no requieren instancia de clase)
- ✅ Reutilizables fuera de la clase
- ✅ Composición más fácil

**Ejemplo:**
```python
# ANTES (método de clase)
class VoiceCloner:
    def _validate_audio_segment(self, segment, sr):
        ...

# DESPUÉS (función pura)
def validate_audio_segment(segment: np.ndarray, sample_rate: int) -> tuple:
    ...
```

---

### 5. Configuración Centralizada (YAML)

**Decisión:** Un único `config.yaml` como fuente de verdad

**Razones:**
- ✅ Evita hardcoding de parámetros
- ✅ Fácil ajuste sin cambiar código
- ✅ Diferentes configs por entorno (dev, prod, test)

**Carga:**
```python
from ml.config import load_config
config = load_config("ml/config.yaml")
```

---

## Optimizaciones de Performance

### Cuellos de Botella Identificados

| Operación | Tiempo (RTX 3060) | Optimización |
|-----------|-------------------|--------------|
| **Carga de modelos** | ~3-4s | Lazy loading + pre-carga en producción |
| **VAD (audio 120s)** | ~0.5s | ✅ Ya optimizado (WebRTC) |
| **Denoising** | ~1-2s | Condicional (solo si SNR < 15dB) |
| **Embedding extraction** | ~0.8-1.2s | ✅ Caché de source embeddings |
| **Tone conversion** | ~0.3-0.5s | ✅ GPU acceleration |
| **MeloTTS synthesis** | ~0.5-0.8s | ✅ GPU acceleration |

### Roadmap de Optimización (Phase 2+)

```mermaid
graph TD
    A[Benchmarking en Surface] --> B{RTF ≤ 0.5?}
    B -->|Sí| C[✅ Mantener PyTorch]
    B -->|No| D[Exportar a ONNX FP32]
    D --> E{RTF ≤ 0.5?}
    E -->|Sí| F[✅ Deploy ONNX FP32]
    E -->|No| G[Quantization INT8]
    G --> H{RTF ≤ 0.5?}
    H -->|Sí| I[✅ Deploy ONNX INT8]
    H -->|No| J[⚠️ Re-evaluar modelo base]

    style C fill:#c8e6c9
    style F fill:#c8e6c9
    style I fill:#c8e6c9
    style J fill:#ffcdd2
```

---

## Deployment Architecture (Phase 5)

### VM-based Deployment

```mermaid
graph TB
    subgraph "Internet"
        USER[👤 Usuario<br/>Surface Tablet]
    end

    subgraph "Azure VM (Ubuntu 22.04)"
        NGINX[Nginx<br/>Reverse Proxy]
        UVICORN[Uvicorn<br/>FastAPI App]

        subgraph "Docker Compose"
            API[voicekit-api<br/>Container]
            PG[(PostgreSQL<br/>Voice metadata)]
        end
    end

    subgraph "Storage"
        BLOB[Azure Blob Storage<br/>Embeddings + Audio]
    end

    USER -->|HTTPS| NGINX
    NGINX --> UVICORN
    UVICORN --> API
    API --> PG
    API --> BLOB

    style USER fill:#e1f5ff
    style NGINX fill:#4CAF50
    style API fill:#2196F3
    style PG fill:#FF9800
    style BLOB fill:#9C27B0
```

**Stack de Deployment:**
- **VM:** Azure Standard_D4s_v3 (4 vCPU, 16GB RAM)
- **OS:** Ubuntu 22.04 LTS
- **Web Server:** Nginx (reverse proxy + TLS)
- **App Server:** Uvicorn (ASGI)
- **Container:** Docker + Docker Compose
- **DB:** PostgreSQL 15 (migration de filesystem)
- **Storage:** Azure Blob Storage (embeddings + audio)

---

## Seguridad y Privacy

### Threat Model

```mermaid
graph LR
    A[Amenazas] --> B[Acceso no autorizado<br/>a voces]
    A --> C[Interceptación<br/>de audio]
    A --> D[Pérdida de datos]
    A --> E[Inferencia de identidad<br/>desde embedding]

    B --> F[Mitigación:<br/>JWT auth + RBAC]
    C --> G[Mitigación:<br/>TLS 1.3]
    D --> H[Mitigación:<br/>Backup automático]
    E --> I[Mitigación:<br/>Encryption at rest]

    style A fill:#ffcdd2
    style F fill:#c8e6c9
    style G fill:#c8e6c9
    style H fill:#c8e6c9
    style I fill:#c8e6c9
```

### Medidas de Seguridad (Phase 5)

| Amenaza | Mitigación | Estado |
|---------|------------|--------|
| **Man-in-the-Middle** | TLS 1.3 con certificado válido | 🚧 Phase 5 |
| **Acceso no autorizado** | JWT authentication + RBAC | 🚧 Phase 5 |
| **Data breach** | Encryption at rest (AES-256) | 🚧 Phase 5 |
| **Audio leakage** | Síntesis offline en dispositivo | ✅ Por diseño |
| **Embedding theft** | Checksums SHA-256 en Voice Packs | 🚧 Phase 2 |

---

## Escalabilidad

### Límites del Sistema

| Métrica | MVP (Phase 1-2) | Producción (Phase 5) |
|---------|-----------------|----------------------|
| **Voces concurrentes** | 10-50 | 100-500 |
| **Síntesis/min** | 10-20 | 100-200 |
| **Usuarios activos** | <100 | <1000 |
| **Storage por voz** | ~1KB (embedding) + 1-5MB (audio original) | ~1KB + audio opcional |

### Bottlenecks y Soluciones

**Bottleneck 1: Modelo en memoria**
- **Problema:** Un modelo OpenVoice cargado = ~2-3GB RAM
- **Solución:** Model pooling (max 3 workers, compartiendo modelo)

**Bottleneck 2: Concurrencia CPU/GPU**
- **Problema:** Síntesis bloquea thread
- **Solución:** Task queue (Celery + Redis, Phase 5)

**Bottleneck 3: Storage de audio**
- **Problema:** 1000 voces × 5MB = 5GB
- **Solución:** Azure Blob Storage (escalable, barato)

---

## Recursos Adicionales

- **Roadmap Técnico**: [Roadmap](roadmap.md)
- **Módulos de Referencia**: [Modules Reference](modules-reference.md)
- **Configuración**: [Configuration](configuration.md)
- **ADRs**: [Architecture Decision Records](adr/)

---

*Última actualización: 2025-10-17*
