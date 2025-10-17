# VoiceKit - Clonación de Voz Personalizada para AAC

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Status: Alpha](https://img.shields.io/badge/status-alpha-orange.svg)]()

[](./backend/static/captura.png)

**VoiceKit-NeuFiTech** es un sistema de síntesis de voz personalizada (TTS) para aplicaciones de Comunicación Aumentativa y Alternativa (AAC), diseñado específicamente para personas con ELA u otras condiciones que afectan el habla. Utiliza **OpenVoice V2** con **clonación de voz zero-shot** para crear voces personalizadas desde mínimas muestras de audio.

> **Target:** Microsoft Surface con eye-tracking | **Idioma:** Español (es-AR) | **Técnica:** Zero-shot voice cloning

---

## Características Principales

- **Clonación de voz zero-shot** - Crea voces personalizadas con solo 30-60 segundos de audio
- **Preprocesamiento automático** - VAD, normalización, denoising y validación de calidad
- **Síntesis offline** - Funciona sin conexión para privacidad y baja latencia
- **API REST + Web UI** - Interfaz web intuitiva y endpoints RESTful
- **CLI completo** - Herramienta de línea de comandos para enrollment y síntesis
- **Optimizado para producción** - Caché de embeddings, soporte GPU/CPU, métricas de calidad

---

## Demo

```bash
# Enrollar voz desde audio de referencia
voicekit enroll --audio mi_voz.wav --name "Juan" --lang es-AR

# Sintetizar voz personalizada
voicekit synthesize --voice-id {{voice_id}} --text "Hola mamá, cómo estás hoy" --output salida.wav
```

**Audio de ejemplo:** *(Próximamente - placeholder para demo.wav)*

---

## Arquitectura del Sistema

```mermaid
graph TB
    A[Audio crudo<br/>WAV/FLAC/MP3] --> B[Audio Preprocessor]
    B --> C[VAD + Normalización<br/>+ Denoising]
    C --> D[Voice Cloner<br/>OpenVoice V2]
    D --> E[Tone Color Embedding<br/>256-dim vector]
    E --> F[Voice Registry<br/>Filesystem Storage]

    G[Texto de entrada] --> H[MeloTTS<br/>Base Synthesis]
    E --> H
    H --> I[Tone Color Converter]
    I --> J[HiFi-GAN Vocoder]
    J --> K[Audio Sintetizado<br/>24kHz WAV]

    style D fill:#4CAF50
    style H fill:#2196F3
    style I fill:#FF9800
```

**Flujo:** Audio → Preprocesamiento → Extracción de embedding → Síntesis base → Conversión de tono → Audio final

---

## Requisitos del Sistema

### Software

- **Python:** 3.10 o superior
- **PyTorch:** 2.0+ (con CUDA 11.8+ opcional para GPU)
- **ffmpeg:** (opcional, para conversión de formatos)

### Hardware

**Desarrollo (con GPU):**
- GPU: NVIDIA RTX 2060+ (6GB VRAM mínimo)
- RAM: 8GB mínimo
- Disco: 5GB (modelos + checkpoints)

**Producción (Surface CPU):**
- CPU: Intel i5 8th gen o superior
- RAM: 8GB mínimo
- Disco: 3GB (modelos optimizados)

---

## Instalación

### Instalación Rápida

```bash
# 1. Clonar repositorio
git clone https://github.com/{{usuario}}/voicekit-neufitech.git
cd voicekit-neufitech

# 2. Crear entorno virtual
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Instalar OpenVoice V2
pip install git+https://github.com/myshell-ai/OpenVoice.git

# 5. Descargar diccionario (necesario para MeloTTS)
python -m unidic download

# 6. Descargar checkpoints de OpenVoice V2
# Seguir instrucciones en: https://github.com/myshell-ai/OpenVoice
# Colocar en: ./checkpoints_v2/
```

### Verificación de Instalación

```bash
# Verificar PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

# Verificar OpenVoice
python -c "from openvoice.api import ToneColorConverter; print('OpenVoice OK')"

# Verificar instalación completa
python example_usage.py
```

Para instrucciones detalladas, consulta [Getting Started](docs/getting-started.md).

---

## Uso

### 1. Interfaz Web (Recomendado)

```bash
# Iniciar servidor
python run_server.py

# Abrir navegador en: http://localhost:8000
```

**Interfaz web incluye:**
- Drag & drop para subir audios
- Visualización de métricas de calidad (SNR, duración)
- Reproductor integrado
- Control de velocidad de síntesis

### 2. API REST

```bash
# Enrollar voz
curl -X POST http://localhost:8000/api/v1/voices/enroll \
  -F "audio=@mi_voz.wav" \
  -F "name=Juan" \
  -F "language=es-AR"

# Sintetizar voz
curl -X POST http://localhost:8000/api/v1/voices/synthesize \
  -H "Content-Type: application/json" \
  -d '{"voice_id": "{{uuid}}", "text": "Hola mundo", "speed": 1.0}' \
  --output resultado.wav
```

Ver [API Usage](docs/api-usage.md) para documentación completa.

### 3. CLI (Línea de Comandos)

```bash
# Enrollar voz desde múltiples archivos
voicekit enroll \
  --audio audio1.wav \
  --audio audio2.wav \
  --name "María López" \
  --lang es-AR

# Sintetizar voz
voicekit synthesize \
  --voice-id {{voice_id}} \
  --text "Necesito ayuda por favor" \
  --output output.wav \
  --speed 1.0

# Listar voces enrolladas
voicekit list

# Eliminar voz
voicekit delete --voice-id {{voice_id}}
```

---

## Configuración

El sistema usa `ml/config.yaml` para configuración centralizada:

```yaml
model:
  device: "cuda"  # "cuda" para GPU, "cpu" para CPU
  checkpoint_path: "./checkpoints_v2"

audio:
  sample_rate: 24000
  target_lufs: -23.0
  min_snr_db: 15.0
  vad_aggressiveness: 2  # 0-3, 2 = balanceado

enrollment:
  min_duration_s: 30.0  # Mínimo de audio de voz (post-VAD)
  max_duration_s: 600.0  # Máximo 10 minutos

synthesis:
  default_speed: 1.0
  max_text_length: 3000
```

Ver [Configuration Guide](docs/configuration.md) para todas las opciones.

---

## Requisitos de Audio de Entrada

### Para Enrollment (Creación de Perfil de Voz)

- **Formato:** WAV o FLAC preferido (MP3 aceptado con auto-conversión)
- **Duración:** 30-60 segundos mínimo de voz clara (recomendado: 60-180s)
- **Sample rate:** 16kHz o superior (normalizado a 24kHz)
- **Canales:** Mono preferido (stereo se convierte automáticamente)
- **SNR:** ≥ 15 dB recomendado
- **Calidad:** Audio limpio, sin mucho ruido de fondo

**El sistema aplica automáticamente:**
1. Voice Activity Detection (elimina silencios)
2. Normalización de loudness (EBU R128)
3. Denoising condicional (si SNR < 15dB)
4. Validación de calidad

Ver [Audio & Voices Guide](docs/audio-and-voices.md) para mejores prácticas.

---

## Troubleshooting

### Error: "Audio too short"

**Causa:** El audio después de remover silencios (VAD) es menor a 30 segundos.

**Solución:**
```bash
# Opción 1: Proporciona más archivos de audio
voicekit enroll --audio file1.wav --audio file2.wav --name "Usuario"

# Opción 2: Verifica que el audio contenga voz (no solo silencio)

# Opción 3: Ajusta parámetros VAD en config.yaml (menos agresivo)
vad_aggressiveness: 1  # Cambiar de 2 a 1
```

### Error: "Failed to load OpenVoice V2 models"

**Causa:** Checkpoints no descargados o ruta incorrecta.

**Solución:**
```bash
# 1. Descargar checkpoints desde repo oficial
# https://github.com/myshell-ai/OpenVoice

# 2. Verificar estructura de directorios
checkpoints_v2/
├── base_speakers/
│   └── ses/
└── converter/
    ├── config.json
    └── checkpoint.pth

# 3. Ajustar ruta en config.yaml si es necesario
checkpoint_path: "./checkpoints_v2"
```

### Warning: "Low SNR detected"

**Causa:** Audio con mucho ruido de fondo.

**Solución:**
- Re-grabar en ambiente más silencioso
- El sistema aplicará denoising automáticamente
- Si la calidad sigue siendo baja, considerar usar un micrófono mejor

### Síntesis lenta (>10s para 100 palabras)

**Causa:** Ejecutando en CPU sin optimizaciones.

**Soluciones:**
```bash
# Verificar si GPU está disponible
python -c "import torch; print(torch.cuda.is_available())"

# Si tienes GPU pero retorna False, reinstalar PyTorch con CUDA:
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cu118

# Si no tienes GPU: El caché de embeddings mejora velocidad en ~40%
# (ya habilitado por defecto)
```

Ver más en [FAQ y Troubleshooting Completo](docs/getting-started.md#troubleshooting).

---

## Estructura del Proyecto

```
voicekit/
├── ml/                          # Módulo ML principal (Fase 1)
│   ├── audio_preprocessor.py   # Preprocesamiento de audio
│   ├── voice_cloner.py         # Wrapper OpenVoice V2 + MeloTTS
│   ├── voice_registry.py       # Gestión de perfiles de voz
│   ├── exceptions.py           # Excepciones personalizadas
│   ├── config.py               # Configuración
│   ├── main.py                 # CLI principal
│   └── tests/                  # Tests unitarios
├── backend/                     # API REST (Fase 2)
│   ├── app.py                  # FastAPI application
│   ├── routers/                # Endpoints REST
│   ├── services/               # Lógica de negocio
│   └── tests/
├── checkpoints_v2/             # Modelos OpenVoice V2 (gitignored)
├── data/
│   ├── voices/                 # Perfiles de voz persistidos
│   ├── audios_raw/            # Audio uploads temporales
│   └── audios_synthesized/    # Resultados de síntesis
├── docs/                       # Documentación
├── requirements.txt
├── setup.py
├── pytest.ini
└── README.md
```

Ver [Architecture](docs/architecture.md) para detalles técnicos completos.

---

## Métricas de Calidad

### Objetivos de Fase 1 (Desarrollo)

- **MOS subjetivo:** ≥ 3.5/5 (evaluación interna)
- **Similitud de tone color:** ≥ 0.80 (cosine similarity)
- **TTFT (Time to First Token):** < 2s en GPU
- **RTF (Real-Time Factor):** < 0.3 para 100 palabras
- **Cobertura de tests:** ≥ 70%

### Objetivos de Fase 2 (Producción en Surface)

- **TTFT:** < 500ms (p50), < 700ms (p95)
- **RTF:** ≤ 0.5
- **Uso de RAM:** < 1.5GB por proceso
- **Disponibilidad:** ≥ 95% uptime

---

## Roadmap

### Fase 1 (Completada) - MVP Técnico

- [x] Preprocesamiento de audio (VAD, normalización, denoising)
- [x] Wrapper OpenVoice V2 + MeloTTS
- [x] Registro de perfiles de voz
- [x] CLI básico
- [x] API REST + Web UI
- [x] Tests unitarios

### Fase 2 (Próxima) - Voice Packs Portables

- [ ] Formato de Voice Pack (.vkpack)
- [ ] SDK para Windows
- [ ] Optimización ONNX + quantization
- [ ] Validación en hardware Surface

### Fase 3 (Opcional) - Adapters/LoRA

- [ ] Fine-tuning ligero con LoRA
- [ ] Evaluación A/B vs zero-shot
- *(Solo si MOS < 3.5 con zero-shot)*

### Fase 4 - Integración AAC

- [ ] Integración con eye-tracking
- [ ] SDK Python para apps AAC
- [ ] Síntesis streaming

### Fase 5 - Producción

- [ ] Seguridad y privacidad
- [ ] Monitoreo y observabilidad
- [ ] Deployment

Ver [Roadmap Detallado](docs/roadmap.md) para análisis completo de alternativas y decisiones técnicas.

---

## Desarrollo

### Ejecutar Tests

```bash
# Todos los tests
pytest

# Con cobertura
pytest --cov=ml --cov-report=html

# Test específico
pytest ml/tests/test_preprocessor.py -v
```

### Code Quality

```bash
# Formatear código
black ml/ backend/

# Linter
flake8 ml/ backend/

# Type checking
mypy ml/
```

### Agregar Nuevas Características

1. Leer `CLAUDE.md` para filosofía del proyecto
2. Consultar `docs/architecture.md` para entender la arquitectura
3. Escribir tests primero (TDD)
4. Implementar cambios
5. Verificar que pasan todos los tests y linters

---

## Contribuir

Este proyecto sigue un enfoque **minimalista y pragmático**. Antes de contribuir:

1. Lee [`CLAUDE.md`](CLAUDE.md) - Guía completa para Claude Code
2. Revisa [`docs/architecture.md`](docs/architecture.md) - Arquitectura del sistema
3. Asegúrate de que tu contribución es **estrictamente necesaria**
4. Escribe tests para nuevo código
5. Sigue las convenciones de código existentes (black, flake8, mypy)

---

## Licencia

*(Por definir - recomendado: MIT License)*

Este proyecto usa:
- **OpenVoice V2:** MIT License
- **MeloTTS:** MIT License

---

## Contacto y Soporte

- **Proyecto:** VoiceKit-NeuFiTech
- **Propósito:** Asistivo (AAC para personas con ELA y condiciones similares)
- **Documentación:** [/docs](docs/)
- **Issues:** *(Configurar GitHub Issues)*

---

## Referencias

- [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) - Modelo de clonación de voz
- [MeloTTS](https://github.com/myshell-ai/MeloTTS) - Motor TTS base
- [PyTorch](https://pytorch.org/) - Framework de ML
- [Librosa](https://librosa.org/) - Procesamiento de audio
- [FastAPI](https://fastapi.tiangolo.com/) - Framework REST API

---

## FAQ

**P: ¿Cuánto audio necesito para crear una voz personalizada?**

R: Mínimo 30 segundos de voz clara después de remover silencios. Recomendamos 60-180 segundos para mejor calidad.

**P: ¿Puedo usar esto para clonar voces sin consentimiento?**

R: **NO.** Este proyecto es exclusivamente para uso asistivo (AAC) y requiere consentimiento explícito del titular de la voz o tutor legal.

**P: ¿Funciona sin conexión a internet?**

R: Sí, una vez que el perfil de voz está creado, la síntesis funciona completamente offline.

**P: ¿Qué idiomas soporta?**

R: Actualmente optimizado para español argentino (es-AR). OpenVoice V2 soporta también inglés, francés, chino, japonés y coreano.

**P: ¿Necesito GPU para usar el sistema?**

R: No es obligatorio. El sistema funciona en CPU, aunque más lento. GPU acelera la síntesis 5-10x.

**P: ¿Cómo mejoro la calidad de la voz sintetizada?**

R:
1. Usa audio de mejor calidad (SNR > 18dB)
2. Proporciona más audio de referencia (60-180s)
3. Graba en ambiente silencioso
4. Usa micrófono de buena calidad

---

*Generado con VoiceKit - Sistema de clonación de voz personalizada para AAC*
