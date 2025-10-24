# VoiceKit API Documentation

## Base URL
```
http://localhost:8000/api/v1
```

## Authentication
Currently no authentication required (add for production)

## Endpoints

### 1. Voice Enrollment
**POST** `/voices/enroll`

Enroll a new voice for cloning.

**Request:**
- Method: `multipart/form-data`
- Fields:
  - `audio_file`: Audio file (WAV, MP3, M4A)
  - `name`: Voice name
  - `language`: Language code (default: "en")

**Response:**
```json
{
  "voice_id": "uuid",
  "name": "string",
  "duration_s": 45.2,
  "quality_score": 0.92,
  "warnings": []
}
```

### 2. Voice Synthesis
**POST** `/voices/synthesize`

Synthesize speech using enrolled voice.

**Request:**
```json
{
  "voice_id": "uuid",
  "text": "Text to synthesize",
  "language": "en",
  "model": "chatterbox",
  "speed": 1.0,
  "params": {
    "cfg_weight": 0.5,
    "exaggeration": 0.5
  }
}
```

**Response:**
- Audio file (WAV format)

### 3. List Voices
**GET** `/voices`

Get all enrolled voices.

**Response:**
```json
[
  {
    "voice_id": "uuid",
    "name": "string",
    "language": "en",
    "duration_s": 45.2,
    "created_at": "2024-01-01T00:00:00Z"
  }
]
```

### 4. Delete Voice
**DELETE** `/voices/{voice_id}`

Delete an enrolled voice.

**Response:**
```json
{
  "message": "Voice deleted successfully"
}
```

### 5. System Info
**GET** `/system/info`

Get system status and configuration.

**Response:**
```json
{
  "status": "ok",
  "device": "cuda",
  "default_provider": "chatterbox",
  "voice_count": 5,
  "cache_info": {
    "cached_instances": 1,
    "providers": ["chatterbox"]
  }
}
```

## Error Responses

All errors follow this format:
```json
{
  "detail": "Error description"
}
```

**Status Codes:**
- `200`: Success
- `400`: Bad Request
- `404`: Not Found
- `422`: Validation Error
- `500`: Internal Server Error

## Rate Limiting
- Default: 100 requests per minute
- Synthesis: 10 requests per minute

## Language Codes
Common supported languages:
- `en` - English
- `es` - Spanish
- `fr` - French
- `de` - German
- `it` - Italian
- `pt` - Portuguese
- `ru` - Russian
- `zh` - Chinese
- `ja` - Japanese
- `ko` - Korean

Full list: 100+ languages supported by Chatterbox

## Parameters

### CFG Weight (0.0 - 1.0)
Controls guidance strength:
- `0.0`: No guidance
- `0.5`: Balanced (default)
- `1.0`: Maximum guidance

### Exaggeration (0.0 - 1.0)
Controls voice characteristics:
- `0.0`: Natural
- `0.5`: Balanced (default)
- `1.0`: Maximum exaggeration

## Examples

### cURL
```bash
# Enroll voice
curl -X POST http://localhost:8000/api/v1/voices/enroll \
  -F "audio_file=@voice.wav" \
  -F "name=John" \
  -F "language=en"

# Synthesize
curl -X POST http://localhost:8000/api/v1/voices/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "voice_id": "uuid",
    "text": "Hello world",
    "language": "en"
  }' \
  --output output.wav
```

### Python
```python
import requests

# Enroll
with open("voice.wav", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/voices/enroll",
        files={"audio_file": f},
        data={"name": "John", "language": "en"}
    )
    voice_id = response.json()["voice_id"]

# Synthesize
response = requests.post(
    "http://localhost:8000/api/v1/voices/synthesize",
    json={
        "voice_id": voice_id,
        "text": "Hello world",
        "language": "en"
    }
)
with open("output.wav", "wb") as f:
    f.write(response.content)
```
