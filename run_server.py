"""
Run the VoiceKit API server.

Usage:
    python run_server.py
"""

import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("Starting VoiceKit API Server")
    print("=" * 60)
    print("\nServer will be available at:")
    print("  - Web Interface: http://localhost:8000")
    print("  - API Docs: http://localhost:8000/docs")
    print("  - API ReDoc: http://localhost:8000/redoc")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 60)
    print()

    uvicorn.run(
        "backend.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload on code changes
        log_level="info"
    )
