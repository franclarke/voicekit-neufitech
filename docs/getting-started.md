# Getting Started - VoiceKit

Esta guía te llevará desde la instalación hasta tu primera síntesis de voz en menos de 15 minutos.

---

## Requisitos Previos

### Hardware Mínimo
- **GPU recomendada**: NVIDIA RTX 2060 o superior (6GB+ VRAM)
- **CPU alternativa**: Intel i5 8th gen+ o AMD Ryzen 5 3600+ (más lento)
- **RAM**: 8GB mínimo, 16GB recomendado
- **Almacenamiento**: 10GB libres (modelos + datos)

### Software
- **Python**: 3.10 o superior
- **Sistema Operativo**: Windows 10/11 (primario), Linux/macOS soportado
- **CUDA Toolkit**: 11.8+ (si usas GPU NVIDIA)

---

## Instalación

### 1. Clonar el Repositorio

```bash
git clone https://github.com/{{TU_USUARIO}}/voicekit.git
cd voicekit
```

### 2. Crear Entorno Virtual

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar Dependencias

```bash
# Instalar PyTorch con soporte CUDA (GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Instalar VoiceKit y dependencias
pip install -r requirements.txt
```

**Verificar instalación de PyTorch:**
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA disponible: {torch.cuda.is_available()}')"
```

Deberías ver:
```
PyTorch: 2.0.1+cu118
CUDA disponible: True
```

### 4. Descargar Modelos OpenVoice V2

```bash
# Clonar el repositorio de OpenVoice
git clone https://github.com/myshell-ai/OpenVoice.git temp_openvoice

# Copiar checkpoints al proyecto
mkdir checkpoints_v2
cp -r temp_openvoice/checkpoints_v2/* checkpoints_v2/

# Limpiar repositorio temporal
rm -rf temp_openvoice
```

**Estructura esperada:**
```
checkpoints_v2/
├── base_speakers/
│   └── ses/
├── converter/
└── config.json
```

**Tamaño total:** ~2GB

---

## Primer Uso - Enrollment de Voz

### 1. Preparar Audio de Entrenamiento

Graba o consigue un archivo de audio con estas características:

- **Duración**: 60-120 segundos (mínimo 30s)
- **Formato**: WAV, FLAC, o MP3
- **Calidad**: Voz clara, sin ruido de fondo excesivo
- **Contenido**: Lectura natural, conversación, o frases variadas

**Ejemplo de audio válido:**
```
data/audios_raw/mi_voz.wav
- Duración: 90 segundos
- Sample rate: 44100 Hz
- Formato: WAV mono
- SNR estimado: >15dB
```

### 2. Enrollar la Voz (CLI)

```bash
# Método 1: Usando el CLI de VoiceKit
python ml/main.py enroll \
  --audio data/audios_raw/mi_voz.wav \
  --name "Mi Voz Personal" \
  --lang es

# Método 2: Usando el módulo directamente
voicekit enroll --audio mi_voz.wav --name "Usuario" --lang es
```

**Salida esperada:**
```
[INFO] Cargando audio: mi_voz.wav
[INFO] Duración original: 90.3s
[INFO] Aplicando VAD (Voice Activity Detection)...
[INFO] Duración útil post-VAD: 82.1s ✓
[INFO] SNR estimado: 18.2 dB ✓
[INFO] Normalizando loudness a -23 LUFS...
[INFO] Extrayendo tone color embedding...
[INFO] ✓ Voz enrollada exitosamente
[INFO] Voice ID: a3f2e8d4-7c1b-4a5e-9f2d-8e3c1a4b7d9f
```

**¿Qué sucede internamente?**
1. Validación de formato y duración
2. Voice Activity Detection (elimina silencios)
3. Estimación de SNR (Signal-to-Noise Ratio)
4. Denoising condicional (solo si SNR < 15dB)
5. Normalización de loudness (EBU R128)
6. Extracción de tone color embedding (256-dim vector)
7. Guardado del perfil en `data/voices/{voice_id}/`

### 3. Listar Voces Enrolladas

```bash
python ml/main.py list
```

**Salida:**
```
╭─────────────────────────────────────────────────────────╮
│ Voces Enrolladas                                        │
├─────────────────────────────────────────────────────────┤
│ ID: a3f2e8d4-7c1b-4a5e-9f2d-8e3c1a4b7d9f               │
│ Nombre: Mi Voz Personal                                 │
│ Idioma: es                                              │
│ Fecha: 2025-10-17 14:32:15                             │
│ Duración audio: 82.1s                                   │
│ SNR: 18.2 dB                                            │
╰─────────────────────────────────────────────────────────╯
```

---

## Primera Síntesis de Voz

### 1. Sintetizar Texto con tu Voz

```bash
python ml/main.py synthesize \
  --voice-id a3f2e8d4-7c1b-4a5e-9f2d-8e3c1a4b7d9f \
  --text "Hola, esta es mi voz personalizada generada con VoiceKit." \
  --output mi_primera_sintesis.wav \
  --speed 1.0
```

**Parámetros opcionales:**
- `--speed`: Velocidad de habla (0.5 - 2.0, default: 1.0)
- `--language`: Idioma de síntesis (default: es)
- `--tau`: Control de temperatura para tone color (0.1 - 1.0, default: 0.3)

**Salida esperada:**
```
[INFO] Cargando perfil de voz: Mi Voz Personal
[INFO] Cargando modelos OpenVoice V2...
[INFO] Sintetizando texto (48 caracteres)...
[INFO] TTFT (Time to First Token): 1.2s
[INFO] RTF (Real-Time Factor): 0.21
[INFO] ✓ Audio generado: mi_primera_sintesis.wav
[INFO] Duración: 3.8s @ 24kHz
```

### 2. Reproducir el Audio

```bash
# Windows
start mi_primera_sintesis.wav

# Linux
aplay mi_primera_sintesis.wav

# macOS
afplay mi_primera_sintesis.wav
```

---

## Inicio Rápido - API Web (Opcional)

Si prefieres usar una interfaz web en lugar del CLI:

### 1. Iniciar el Servidor

```bash
python run_server.py
```

**Salida:**
```
INFO:     Started server process [12345]
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

### 2. Abrir Interfaz Web

Navega a: [http://localhost:8000](http://localhost:8000)

### 3. Usar la API REST

**Enrollment:**
```bash
curl -X POST http://localhost:8000/api/v1/voices/enroll \
  -F "file=@mi_voz.wav" \
  -F "name=Mi Voz" \
  -F "language=es"
```

**Synthesis:**
```bash
curl -X POST http://localhost:8000/api/v1/voices/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "voice_id": "a3f2e8d4-7c1b-4a5e-9f2d-8e3c1a4b7d9f",
    "text": "Hola mundo",
    "speed": 1.0
  }' \
  --output sintesis.wav
```

---

## Verificación de Instalación

### Test Rápido

Ejecuta el script de verificación:

```bash
python -c "
from ml.voice_cloner import VoiceCloner
from ml.audio_preprocessor import validate_audio
import torch

print(f'✓ PyTorch: {torch.__version__}')
print(f'✓ CUDA: {torch.cuda.is_available()}')
print(f'✓ VoiceCloner importado correctamente')
print(f'✓ AudioPreprocessor importado correctamente')
print('¡Todo listo para usar VoiceKit!')
"
```

### Tests Unitarios (Opcional)

```bash
# Instalar pytest
pip install pytest pytest-cov

# Ejecutar tests
pytest ml/tests/ -v --cov=ml
```

---

## Estructura de Datos

Después del enrollment, tu directorio `data/` tendrá esta estructura:

```
data/
├── voices/
│   └── a3f2e8d4-7c1b-4a5e-9f2d-8e3c1a4b7d9f/
│       ├── metadata.json
│       └── embedding.npy
├── audios_raw/
│   └── mi_voz.wav
└── audios_synthesized/
    └── mi_primera_sintesis.wav
```

**metadata.json:**
```json
{
  "voice_id": "a3f2e8d4-7c1b-4a5e-9f2d-8e3c1a4b7d9f",
  "name": "Mi Voz Personal",
  "language": "es",
  "created_at": "2025-10-17T14:32:15",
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

## Próximos Pasos

Ahora que tienes VoiceKit funcionando:

1. **Mejora la calidad**: Lee [Audio & Voices](audio-and-voices.md) para optimizar tus grabaciones
2. **Configura parámetros**: Consulta [Configuration](configuration.md) para ajustar el sistema
3. **Explora la API**: Revisa [API Usage](api-usage.md) para casos de uso avanzados
4. **Comprende la arquitectura**: Lee [Architecture](architecture.md) si quieres contribuir

---

## Solución de Problemas Comunes

### Error: "CUDA out of memory"

**Causa:** GPU con poca VRAM (<6GB)

**Solución:**
```python
# Editar ml/config.yaml
model:
  device: "cpu"  # Cambiar de "cuda" a "cpu"
```

**Trade-off:** Síntesis será 3-5x más lenta, pero funcional.

---

### Error: "InsufficientAudioError: Audio < 30s"

**Causa:** Demasiado silencio en el audio original

**Solución:**
1. Graba más contenido de voz (apunta a 60-120s)
2. Reduce VAD aggressiveness en `ml/config.yaml`:
   ```yaml
   audio:
     vad_aggressiveness: 1  # Cambiar de 2 a 1
   ```

---

### Error: "LowQualityAudioError: SNR < 15dB"

**Causa:** Audio con mucho ruido de fondo

**Solución:**
1. Re-graba en un ambiente más silencioso
2. Usa audífonos con cancelación de ruido
3. Activa denoising forzado (ver [Audio & Voices](audio-and-voices.md))

---

### Síntesis suena robótica o artificial

**Causa:** Audio de enrollment demasiado corto o de baja calidad

**Solución:**
1. Re-enrolla con 90-120s de audio limpio
2. Ajusta `tau` parameter (controla "agresividad" del tone color):
   ```bash
   # Tau más bajo = más conservador
   python ml/main.py synthesize ... --tau 0.2
   ```

---

## Recursos Adicionales

- **Documentación Completa**: [Docs Index](index.md)
- **Referencia de Módulos**: [Modules Reference](modules-reference.md)
- **Roadmap del Proyecto**: [Roadmap](roadmap.md)
- **GitHub Issues**: [Reportar problemas](https://github.com/{{TU_USUARIO}}/voicekit/issues)

---

*Última actualización: 2025-10-17*
