# Configuration - VoiceKit

Guía completa de configuración del sistema VoiceKit, parámetros de audio, modelos y opciones de síntesis.

---

## Archivo de Configuración Principal

**Ubicación:** `ml/config.yaml`

```yaml
# ============================================================================
# VoiceKit Configuration File
# ============================================================================

# ----------------------------------------------------------------------------
# Model Configuration
# ----------------------------------------------------------------------------
model:
  device: "cuda"                    # "cuda" (GPU) o "cpu"
  checkpoint_path: "./checkpoints_v2"
  lazy_load: true                   # Cargar modelos solo al primer uso
  cache_embeddings: true            # Cachear source embeddings

# ----------------------------------------------------------------------------
# Audio Processing
# ----------------------------------------------------------------------------
audio:
  sample_rate: 24000                # Sample rate para procesamiento (Hz)
  target_lufs: -23.0                # Loudness target (EBU R128 standard)
  min_snr_db: 15.0                  # SNR mínimo aceptable (dB)
  vad_aggressiveness: 2             # Voice Activity Detection (0-3)
  denoise_threshold_snr: 15.0       # SNR threshold para denoising
  denoise_prop_decrease: 0.5        # Intensidad de denoising (0-1)
  preemphasis_coef: 0.97            # Pre-énfasis de altas frecuencias

# ----------------------------------------------------------------------------
# Enrollment Configuration
# ----------------------------------------------------------------------------
enrollment:
  min_duration_s: 30.0              # Duración mínima de audio útil (post-VAD)
  max_duration_s: 600.0             # Duración máxima (10 min)
  min_snr_db: 15.0                  # SNR mínimo para enrollment
  chunk_duration_s: 15.0            # Duración de chunks para audio largo
  chunk_overlap_s: 2.0              # Overlap entre chunks
  validate_segments: true           # Validar calidad de cada chunk

# ----------------------------------------------------------------------------
# Synthesis Configuration
# ----------------------------------------------------------------------------
synthesis:
  max_text_length: 3000             # Máximo de caracteres por síntesis
  default_speed: 1.0                # Velocidad de habla (0.5 - 2.0)
  default_tau: 0.3                  # Temperatura de tone color (0.1 - 1.0)
  chunk_size_ms: 50                 # Tamaño de chunks para streaming (Phase 2)
  default_language: "es"            # Idioma por defecto

# ----------------------------------------------------------------------------
# Storage Configuration
# ----------------------------------------------------------------------------
storage:
  voices_dir: "./data/voices"
  raw_audio_dir: "./data/audios_raw"
  synthesized_dir: "./data/audios_synthesized"
  packs_dir: "./data/packs"         # Voice Packs (Phase 2+)

# ----------------------------------------------------------------------------
# Logging Configuration
# ----------------------------------------------------------------------------
logging:
  level: "INFO"                     # DEBUG, INFO, WARNING, ERROR
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  file: "./logs/voicekit.log"
  console: true
```

---

## Configuración por Secciones

### 1. Model Configuration

#### `device: "cuda"` | `"cpu"`

**Propósito:** Seleccionar dispositivo de inferencia

**Opciones:**
- `"cuda"`: GPU NVIDIA (requiere CUDA Toolkit 11.8+)
- `"cpu"`: CPU (más lento, pero funcional)
- `"auto"`: Auto-detección (usa GPU si está disponible)

**Trade-offs:**

| Device | TTFT (p50) | RTF | VRAM/RAM | Mejor para |
|--------|------------|-----|----------|------------|
| **CUDA** | ~1-2s | 0.2-0.3 | 4-6GB VRAM | Desarrollo, producción con GPU |
| **CPU** | ~5-8s | 0.8-1.2 | 2-3GB RAM | Surface sin GPU, deployment ligero |

**Ejemplo de cambio:**
```yaml
# Para Surface sin GPU dedicada
model:
  device: "cpu"
```

---

#### `lazy_load: true`

**Propósito:** Cargar modelos solo al primer uso (no al inicializar)

**Ventajas:**
- Startup más rápido del CLI/API
- Menor uso de RAM inicial

**Desventajas:**
- Primera síntesis tiene latencia adicional (~2-3s)

**Cuándo desactivar:**
- Producción con alto tráfico (pre-cargar modelos al inicio del servidor)

```yaml
model:
  lazy_load: false  # Pre-cargar modelos al iniciar servidor
```

---

#### `cache_embeddings: true`

**Propósito:** Cachear source embeddings de MeloTTS para mejor performance

**Impacto:**
- Síntesis subsecuentes ~15-20% más rápidas
- Uso adicional de RAM: ~100-200MB por voz enrollada

**Cuándo desactivar:**
- Dispositivos con RAM limitada (<4GB)

---

### 2. Audio Processing

#### `sample_rate: 24000`

**Propósito:** Sample rate estándar para procesamiento

**Valor recomendado:** `24000` (24kHz)

**Por qué 24kHz:**
- OpenVoice V2 está entrenado a 24kHz
- Balance entre calidad y tamaño de archivo
- Frecuencias hasta 12kHz (suficiente para voz humana)

**No cambiar** a menos que uses un modelo TTS diferente.

---

#### `target_lufs: -23.0`

**Propósito:** Loudness target para normalización

**Estándar:** EBU R128 recomienda -23 LUFS para broadcast

**Ajustes posibles:**

| LUFS | Uso | Resultado |
|------|-----|-----------|
| **-23.0** ✅ | Default (broadcast) | Volumen consistente, profesional |
| **-16.0** | Contenido más "loud" | Voz más fuerte, riesgo de clipping |
| **-30.0** | Voz muy suave | Requiere amplificación externa |

**Ejemplo de cambio:**
```yaml
audio:
  target_lufs: -20.0  # Voz ligeramente más fuerte
```

---

#### `min_snr_db: 15.0`

**Propósito:** SNR (Signal-to-Noise Ratio) mínimo aceptable

**Escala de SNR:**

| SNR (dB) | Calidad | Acción |
|----------|---------|--------|
| **< 10** | Muy ruidoso | ❌ Rechazar enrollment |
| **10-15** | Ruidoso | ⚠️ Aplicar denoising agresivo |
| **15-20** | Aceptable | ✅ Aplicar denoising suave |
| **> 20** | Excelente | ✅ No aplicar denoising |

**Ajuste recomendado:**
```yaml
audio:
  min_snr_db: 12.0  # Más permisivo (acepta audio más ruidoso)
```

---

#### `vad_aggressiveness: 2`

**Propósito:** Agresividad del Voice Activity Detection

**Valores posibles:** `0` (suave) - `3` (muy agresivo)

**Comparación:**

| Valor | Descripción | Resultado |
|-------|-------------|-----------|
| **0** | Muy permisivo | Retiene más audio, pero incluye silencios/ruido |
| **1** | Permisivo | Balance hacia retener más audio |
| **2** ✅ | Balanceado | Default recomendado |
| **3** | Agresivo | Elimina más silencios, pero puede cortar palabras |

**Ejemplo de ajuste:**
```yaml
audio:
  vad_aggressiveness: 1  # Más permisivo, útil si VAD corta demasiado
```

---

#### `denoise_prop_decrease: 0.5`

**Propósito:** Intensidad del denoising (0 = sin efecto, 1 = máximo)

**Valores recomendados:**

| Valor | Intensidad | Cuándo usar |
|-------|------------|-------------|
| **0.3-0.4** | Suave | Audio con poco ruido (SNR 15-20dB) |
| **0.5** ✅ | Moderada | Default (SNR 10-15dB) |
| **0.6-0.8** | Agresiva | Audio muy ruidoso (SNR < 10dB) |
| **> 0.8** | Muy agresiva | ⚠️ Puede distorsionar la voz |

**Ejemplo:**
```yaml
audio:
  denoise_prop_decrease: 0.7  # Denoising más agresivo
```

---

### 3. Enrollment Configuration

#### `min_duration_s: 30.0`

**Propósito:** Duración mínima de audio útil (post-VAD) para enrollment

**Recomendaciones:**

| Duración | Calidad Esperada | Uso |
|----------|------------------|-----|
| **10-20s** | Pobre | ⚠️ Solo para pruebas |
| **30-60s** ✅ | Aceptable | Mínimo recomendado |
| **60-120s** ✅✅ | Buena | Ideal para producción |
| **120-300s** ✅✅✅ | Excelente | Máxima calidad (diminishing returns) |

**Ajuste permisivo:**
```yaml
enrollment:
  min_duration_s: 20.0  # Más permisivo (testing solamente)
```

---

#### `chunk_duration_s: 15.0`

**Propósito:** Duración de chunks para procesar audio largo (>60s)

**Por qué chunking:**
- OpenVoice V2 funciona mejor con segmentos de 10-20s
- Permite validación por chunk (descartar chunks ruidosos)
- Evita OOM (Out of Memory) con audio muy largo

**Valores recomendados:** `10.0 - 20.0` segundos

---

### 4. Synthesis Configuration

#### `max_text_length: 3000`

**Propósito:** Máximo de caracteres por síntesis

**Límite recomendado:**
- 3000 caracteres ≈ 2-3 minutos de audio
- Protege contra síntesis accidental de textos largos

**Ajuste:**
```yaml
synthesis:
  max_text_length: 5000  # Textos más largos permitidos
```

---

#### `default_speed: 1.0`

**Propósito:** Velocidad de habla por defecto

**Rango:** `0.5` (lento) - `2.0` (rápido)

**Ejemplos:**

| Speed | Uso |
|-------|-----|
| **0.5-0.7** | Usuarios con dificultades cognitivas |
| **0.8-1.0** ✅ | Velocidad natural |
| **1.2-1.5** | Lectura rápida, eficiencia |
| **> 1.5** | ⚠️ Puede perder inteligibilidad |

**Override en CLI:**
```bash
python ml/main.py synthesize ... --speed 0.8
```

---

#### `default_tau: 0.3`

**Propósito:** Temperatura del tone color converter

**Rango:** `0.1` (conservador) - `1.0` (agresivo)

**Comparación:**

| Tau | Efecto | Resultado |
|-----|--------|-----------|
| **0.1-0.2** | Muy conservador | Voz más "genérica", menos parecido |
| **0.3** ✅ | Balanceado | Default recomendado |
| **0.4-0.6** | Agresivo | Más parecido a la voz original |
| **> 0.7** | Muy agresivo | ⚠️ Posibles artifacts |

**Override en CLI:**
```bash
python ml/main.py synthesize ... --tau 0.5
```

---

### 5. Storage Configuration

#### Directorios de Datos

**Estructura recomendada:**
```
data/
├── voices/              # Perfiles de voz (embeddings + metadata)
├── audios_raw/          # Uploads temporales (borrar después de enrollment)
├── audios_synthesized/  # Outputs de síntesis
└── packs/               # Voice Packs exportados (Phase 2+)
```

**Cambiar ubicación:**
```yaml
storage:
  voices_dir: "/mnt/secure_storage/voices"  # Storage encriptado (producción)
```

---

## Configuración por Entorno

### Desarrollo Local (GPU)

**Objetivo:** Máxima calidad, sin restricciones de performance

```yaml
model:
  device: "cuda"
  lazy_load: true
  cache_embeddings: true

audio:
  min_snr_db: 15.0
  vad_aggressiveness: 2

enrollment:
  min_duration_s: 60.0  # Más estricto para mejor calidad

synthesis:
  default_tau: 0.3
```

---

### Producción en Surface (CPU)

**Objetivo:** Máxima eficiencia en hardware limitado

```yaml
model:
  device: "cpu"
  lazy_load: false      # Pre-cargar modelos al iniciar
  cache_embeddings: false  # Ahorrar RAM

audio:
  min_snr_db: 12.0      # Más permisivo
  vad_aggressiveness: 1  # Menos agresivo (retener más audio)
  denoise_prop_decrease: 0.6  # Denoising más agresivo

enrollment:
  min_duration_s: 30.0  # Más permisivo

synthesis:
  default_speed: 1.0
  default_tau: 0.4      # Más agresivo para mejor parecido
```

---

### Testing / CI

**Objetivo:** Velocidad, mínimo consumo de recursos

```yaml
model:
  device: "cpu"
  lazy_load: true
  cache_embeddings: false

audio:
  min_snr_db: 10.0      # Muy permisivo
  vad_aggressiveness: 1

enrollment:
  min_duration_s: 10.0  # Muy permisivo (solo para tests)

synthesis:
  max_text_length: 500  # Textos cortos para tests rápidos
```

---

## Variables de Entorno

VoiceKit también soporta configuración via environment variables (útil para Docker):

```bash
# Model
export VOICEKIT_DEVICE="cuda"
export VOICEKIT_CHECKPOINT_PATH="/app/checkpoints_v2"

# Audio
export VOICEKIT_MIN_SNR_DB="15.0"
export VOICEKIT_VAD_AGGRESSIVENESS="2"

# Storage
export VOICEKIT_VOICES_DIR="/mnt/data/voices"

# Logging
export VOICEKIT_LOG_LEVEL="INFO"
```

**Precedencia:** `ENV > config.yaml > defaults`

---

## Configuración Avanzada

### Logging Granular

**Habilitar DEBUG para módulo específico:**

```python
# ml/main.py
import logging

logging.getLogger("ml.voice_cloner").setLevel(logging.DEBUG)
logging.getLogger("ml.audio_preprocessor").setLevel(logging.INFO)
```

---

### Customización de VAD

**Para casos especiales (voz muy suave, ruido específico):**

```yaml
audio:
  vad_aggressiveness: 1
  vad_frame_duration_ms: 30  # 10, 20, o 30 ms
  vad_padding_duration_ms: 300  # Padding alrededor de segmentos de voz
```

---

### Performance Profiling

**Habilitar métricas de performance:**

```yaml
logging:
  level: "DEBUG"
  profile_synthesis: true   # Loggear TTFT, RTF, etc.
  profile_enrollment: true  # Loggear tiempos de preprocessing
```

**Salida esperada:**
```
[DEBUG] Enrollment profiling:
  - Audio loading: 0.12s
  - VAD: 0.45s
  - Denoising: 1.23s
  - Normalization: 0.08s
  - Embedding extraction: 2.34s
  - Total: 4.22s
```

---

## Validación de Configuración

**Script de validación:**

```bash
python -c "
from ml.config import load_config
import yaml

config = load_config('ml/config.yaml')
print(yaml.dump(config, default_flow_style=False))
"
```

**Verificar configuración actual:**

```bash
python ml/main.py config --show
```

---

## Migración de Configuración

### De v1.0 a v1.1 (Ejemplo futuro)

```yaml
# DEPRECATED (v1.0)
audio:
  denoise_always: true  # Removido

# NUEVO (v1.1)
audio:
  denoise_mode: "auto"  # "auto", "always", "never"
  denoise_threshold_snr: 15.0
```

**Script de migración:**
```bash
python scripts/migrate_config.py --from v1.0 --to v1.1
```

---

## Recursos Adicionales

- **Configuración de Audio**: [Audio & Voices](audio-and-voices.md)
- **Performance Tuning**: [Optimization Guide](OPTIMIZACION.md)
- **Deployment**: [Architecture](architecture.md)

---

*Última actualización: 2025-10-17*
