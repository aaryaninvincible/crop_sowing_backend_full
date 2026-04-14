# from fastapi import FastAPI
# from fastapi.staticfiles import StaticFiles
# from app.api.routes import router

# app = FastAPI(title="Crop Sowing Time Recommendation API")

# # Serve frontend static files
# app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")

# # Include API routes (they will be prefixed with /api to avoid conflict)
# app.include_router(router, prefix="/api")




# from fastapi import FastAPI
# from fastapi.staticfiles import StaticFiles
# from app.api.routes import router

# app = FastAPI(title=" Smart Farming API")

# # api routes
# app.include_router(router, prefix="/api")

# # front end
# app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")




from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import logging

from app.api.routes import router

# logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# app init
app = FastAPI(
    title="Smart Farming API",
    version="1.0.0",
    description="AI-powered crop sowing recommendation system"
)

# cors config 
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# api routes
app.include_router(router, prefix="/api", tags=["Prediction"])

# root endpoint
@app.get("/")
def home():
    return {
        "message": "🌱 Smart Farming API is running ",
        "docs": "/docs"
    }

# health check
@app.get("/health")
def health():
    return {"status": "ok"}

# frontend safe mount
FRONTEND_DIR = os.getenv("FRONTEND_DIR", "frontend")

try:
    if os.path.exists(FRONTEND_DIR):
        app.mount(
            "/app",
            StaticFiles(directory=FRONTEND_DIR, html=True),
            name="frontend"
        )
        logger.info("Frontend mounted successfully")
    else:
        logger.warning(f"Frontend folder not found: {FRONTEND_DIR}")

except Exception as e:
    logger.error(f"Failed to mount frontend: {str(e)}")