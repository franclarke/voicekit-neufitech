# VoiceKit - Production Voice Cloning System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CUDA 12.1](https://img.shields.io/badge/cuda-12.1-green.svg)](https://developer.nvidia.com/cuda-downloads)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Professional voice cloning and TTS synthesis platform powered by Chatterbox TTS.

## Features

- **100+ Languages** - Full multilingual support
- **Zero-Shot Cloning** - Clone voices with 30 seconds of audio
- **GPU Accelerated** - CUDA support for fast synthesis
- **REST API** - Production-ready with full documentation
- **Smart Caching** - Optimized memory management
- **Audio Processing** - Professional preprocessing pipeline

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/voicekit.git
cd voicekit

# Setup environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your settings
```

### Run Server

```bash
# Production
python run_production.py

# Development
python run_server.py
```

Access the API at `http://localhost:8000`

## API Usage

### Enroll Voice
```bash
curl -X POST http://localhost:8000/api/v1/voices/enroll \
  -F "audio_file=@voice.wav" \
  -F "name=Speaker1" \
  -F "language=en"
```

### Synthesize Speech
```bash
curl -X POST http://localhost:8000/api/v1/voices/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "voice_id": "uuid-here",
    "text": "Hello world",
    "language": "en"
  }' \
  --output output.wav
```

## Configuration

Edit `.env` file:

```env
DEVICE=cuda              # or cpu
API_PORT=8000
DEFAULT_PROVIDER=chatterbox-optimized
```

## Documentation

- [API Documentation](API_DOCUMENTATION.md)
- Interactive API docs: `http://localhost:8000/docs`

## Requirements

- Python 3.10+
- CUDA 12.1 (optional, for GPU acceleration)
- 8GB+ RAM
- 5GB+ disk space

## License

MIT License - See LICENSE file for details
