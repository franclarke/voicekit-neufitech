# VoiceKit - API Web y Uso

## 🚀 Inicio Rápido

### 1. Instalar Dependencias

```bash
pip install -r requirements.txt
```

**Importante**: Asegúrate de tener instalado OpenVoice V2:

```bash
pip install git+https://github.com/myshell-ai/OpenVoice.git
```

### 2. Descargar Checkpoints de OpenVoice V2

Los modelos pre-entrenados deben estar en `./checkpoints_v2/`:

```
checkpoints_v2/
├── base_speakers/
│   └── ses/
└── converter/
    ├── config.json
    └── checkpoint.pth
```

Descarga los checkpoints desde el repositorio oficial de OpenVoice V2:
https://github.com/myshell-ai/OpenVoice

### 3. Ejecutar el Servidor

```bash
python run_server.py
```

El servidor estará disponible en:
- **Interfaz Web**: http://localhost:8000
- **API Docs (Swagger)**: http://localhost:8000/docs
- **API ReDoc**: http://localhost:8000/redoc

## 🎯 Uso de la Interfaz Web

### Enrollar una Voz

1. Abre http://localhost:8000 en tu navegador
2. En la sección "Enrollar Voz":
   - Arrastra o selecciona un archivo de audio (mínimo 30 segundos)
   - Ingresa un nombre para la voz (ej: "Mi Voz", "Juan")
   - Selecciona el idioma
   - Haz clic en "Enrollar Voz"

3. El sistema procesará el audio (puede tomar unos segundos):
   - Aplicará VAD (Voice Activity Detection)
   - Normalizará el volumen
   - Extraerá el embedding de voz
   - Te mostrará la calidad del audio procesado

### Sintetizar Voz

1. Selecciona una voz de la lista "Voces Enrolladas"
2. En la sección "Sintetizar Voz":
   - Escribe el texto que quieres convertir a voz
   - Ajusta la velocidad (0.5x a 2.0x)
   - Haz clic en "Sintetizar"

3. El audio se generará y reproducirá automáticamente
4. Puedes descargar el audio usando los controles del reproductor

## 🔧 Optimizaciones Aplicadas

### Corrección Crítica en voice_cloner.py

Se corrigió un bug donde **no se estaba haciendo conversión de voz real**:

**Antes (❌ Incorrecto)**:
```python
self._tone_converter.convert(
    src_se=tone_color_embedding,  # ❌ Mismo embedding
    tgt_se=tone_color_embedding   # ❌ Mismo embedding
)
```

**Ahora (✅ Correcto)**:
```python
# Extraer embedding del audio base generado por MeloTTS
src_se = se_extractor.get_se(audio_base, ...)

# Convertir del speaker base al speaker objetivo
self._tone_converter.convert(
    src_se=src_se,                    # ✅ Speaker base de MeloTTS
    tgt_se=tone_color_embedding       # ✅ Speaker objetivo del usuario
)
```

Esta corrección hace que la voz sintetizada **realmente se parezca** a la voz del audio de referencia.

## 📡 API Endpoints

### POST /api/v1/voices/enroll
Enrollar una nueva voz desde audio de referencia.

**Request**:
- `audio`: Archivo de audio (multipart/form-data)
- `name`: Nombre de la voz (string)
- `language`: Código de idioma (string, default: "es-AR")

**Response**:
```json
{
  "voice_id": "uuid",
  "name": "Mi Voz",
  "duration_s": 45.2,
  "snr_db": 18.5,
  "quality_score": 7.8,
  "warnings": []
}
```

### POST /api/v1/voices/synthesize
Sintetizar voz usando una voz enrollada.

**Request**:
```json
{
  "voice_id": "uuid",
  "text": "Texto a sintetizar",
  "speed": 1.0,
  "language": "ES"
}
```

**Response**: Archivo de audio WAV (binary)

### GET /api/v1/voices
Listar todas las voces enrolladas.

**Response**:
```json
[
  {
    "voice_id": "uuid",
    "name": "Mi Voz",
    "language": "es-AR",
    "duration_s": 45.2,
    "quality_score": 7.8,
    "created_at": "2024-01-15T10:30:00"
  }
]
```

### GET /api/v1/voices/{voice_id}
Obtener información de una voz específica.

### DELETE /api/v1/voices/{voice_id}
Eliminar una voz.

## 🎨 Características de la Interfaz Web

- **Drag & Drop**: Arrastra archivos de audio directamente
- **Visualización en Tiempo Real**: Muestra el progreso del procesamiento
- **Métricas de Calidad**: Muestra SNR y calidad del audio
- **Reproductor Integrado**: Reproduce el audio sintetizado automáticamente
- **Diseño Responsivo**: Funciona en desktop y tablets
- **Control de Velocidad**: Ajusta la velocidad de síntesis con slider

## 🔍 Troubleshooting

### Error: "No module named 'openvoice'"

Instala OpenVoice V2:
```bash
pip install git+https://github.com/myshell-ai/OpenVoice.git
```

### Error: "checkpoints_v2 not found"

Descarga los checkpoints desde el repo oficial de OpenVoice V2 y colócalos en `./checkpoints_v2/`.

### Error: "InsufficientAudioError"

El audio de referencia debe tener al menos 30 segundos de voz clara. Verifica:
- Duración del audio
- Que no haya mucho silencio
- Que el audio tenga buena calidad (SNR > 15dB)

### La voz sintetizada no suena bien

- Asegúrate de usar audio de referencia de **buena calidad**:
  - Sin ruido de fondo
  - Voz clara y natural
  - Al menos 60 segundos (recomendado)
- Verifica que la calidad reportada sea "Alta" (> 7/10)
- Prueba con diferentes textos

## 🚀 Próximos Pasos

### Optimizaciones Futuras (Opcional)

Si necesitas mejor rendimiento en producción:

1. **ONNX Export**: Exportar modelos a ONNX para inferencia más rápida
2. **Quantización**: INT8 quantization para reducir memoria
3. **GPU**: Cambiar `device="cpu"` a `device="cuda"` en `run_server.py`
4. **Batch Processing**: Procesar múltiples síntesis en paralelo

### Integración con AAC (Fase 4)

El sistema está listo para integrarse con aplicaciones de eye-tracking:
- Los Voice Packs pueden exportarse para uso offline
- La API puede embeberse en tablets Surface
- Latencia optimizada para uso en tiempo real

## 📝 Notas

- Los audios sintetizados se guardan en `./data/audios_synthesized/`
- Los perfiles de voz se guardan en `./data/voices/`
- Los audios temporales se limpian automáticamente

## 🛠️ Desarrollo

Para ejecutar el servidor con auto-reload (recomendado para desarrollo):

```bash
python run_server.py
```

El servidor se recargará automáticamente cuando edites el código.

## 📄 Licencia

Este proyecto usa OpenVoice V2 (MIT License).
