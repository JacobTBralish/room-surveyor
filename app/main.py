"""FastAPI application entry point"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.config import get_settings
from app.utils.logging import setup_logging, get_logger
from app.api.routes import router as api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    settings = get_settings()
    logger = setup_logging(
        level=settings.logging.level,
        log_format=settings.logging.format,
        log_file=settings.logging.file
    )
    logger.info("Starting Room Vision Analysis Service")
    logger.info(f"Environment: {settings.environment}")

    base_url = f"http://{settings.api.host}:{settings.api.port}"
    if settings.api.host == "0.0.0.0":
        base_url = f"http://localhost:{settings.api.port}"

    logger.info(f"")
    logger.info(f"  Server:      {base_url}")
    logger.info(f"  Swagger UI:  {base_url}/docs")
    logger.info(f"  ReDoc:       {base_url}/redoc")
    logger.info(f"  OpenAPI:     {base_url}/openapi.json")
    logger.info(f"")

    yield

    # Shutdown
    logger.info("Shutting down Room Vision Analysis Service")


# Create FastAPI application
app = FastAPI(
    title="Room Vision Analysis Service",
    description="Analyzes conference room images/video to produce accurate 3D spatial data",
    version="0.1.0",
    lifespan=lifespan
)

# Add CORS middleware
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router, prefix="/api/v1")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Room Vision Analysis Service",
        "version": "0.1.0",
        "status": "running",
        "docs": "/docs"
    }


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=True
    )
