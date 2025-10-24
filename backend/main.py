"""
VoiceKit API Main Application
Production-ready FastAPI application
"""

import os
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import routers
from backend.routers import voice


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    print("🚀 Starting VoiceKit API...")
    
    # Apply production optimizations
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TRANSFORMERS_ATTN_IMPLEMENTATION"] = "eager"
    
    yield
    
    # Shutdown
    print("👋 Shutting down VoiceKit API...")
    
    # Cleanup
    from ml.tts import clear_provider_cache
    clear_provider_cache()


# Create FastAPI app
app = FastAPI(
    title="VoiceKit API",
    description="Professional Voice Cloning and TTS Synthesis Platform",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Configure CORS
allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://localhost:3000").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Include routers
app.include_router(voice.router, prefix="/api/v1")


@app.get("/", include_in_schema=False)
async def root():
    """Redirect to API documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "VoiceKit API",
        "version": "1.0.0"
    }


@app.get("/api/v1", tags=["System"])
async def api_info():
    """API information endpoint."""
    return {
        "name": "VoiceKit API",
        "version": "1.0.0",
        "description": "Professional Voice Cloning and TTS Synthesis",
        "documentation": "/docs",
        "endpoints": {
            "voices": "/api/v1/voices",
            "synthesis": "/api/v1/voices/synthesize",
            "enrollment": "/api/v1/voices/enroll",
            "system": "/api/v1/system/info"
        }
    }


if __name__ == "__main__":
    import uvicorn
    
    # Development server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
