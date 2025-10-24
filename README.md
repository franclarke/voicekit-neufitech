# VoiceKit - Clonación de Voz Personalizada para AAC

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-white-FFFFFF.svg)](https://github.com/psf/white)
[![Status: Alpha](https://img.shields.io/badge/status-alpha-orange.svg)]()



**VoiceKit-NeuFiTech** es un sistema de síntesis de voz personalizada (TTS) para aplicaciones de Comunicación Aumentativa y Alternativa (AAC), diseñado específicamente para personas con ELA u otras condiciones que afectan el habla. Utiliza **OpenVoice V2** con **clonación de voz zero-shot** para crear voces personalizadas desde mínimas muestras de audio.

<p align="center">
  <img src="./backend/static/captura.png" alt="Logo del proyecto" width="800"/>
</p>

---

## Características Principales

- **Clonación de voz zero-shot** - Crea voces personalizadas con solo 30-60 segundos de audio
- **Preprocesamiento automático** - VAD, normalización, denoising y validación de calidad
- **Síntesis offline** - Funciona sin conexión para privacidad y baja latencia
- **API REST + Web UI** - Interfaz web intuitiva y endpoints RESTful
- **CLI completo** - Herramienta de línea de comandos para enrollment y síntesis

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

## Instalación

### Instalación Rápida

```bash
# 1. Clonar repositorio
git clone https://github.com/franclarke/voicekit-neufitech.git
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

## Referencias

- [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) - Modelo de clonación de voz
- [MeloTTS](https://github.com/myshell-ai/MeloTTS) - Motor TTS base
- [PyTorch](https://pytorch.org/) - Framework de ML
- [Librosa](https://librosa.org/) - Procesamiento de audio
- [FastAPI](https://fastapi.tiangolo.com/) - Framework REST API
