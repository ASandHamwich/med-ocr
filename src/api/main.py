"""FastAPI application entrypoint and startup resource initialization."""

from contextlib import asynccontextmanager
from fastapi import FastAPI

from src.api.routes import router
from src.ocr.engine.tesseract import TesseractOCREngine
from src.classification.document_classifier import DocumentClassifier

from src.utils.config import load_yaml_config
from src.utils.logger import setup_logging

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Configure logging and initialize shared resources for API request handling.

    Args:
        app (FastAPI): FastAPI application instance.

    Yields:
        None: Returns control to FastAPI after startup setup.
    """
    logger = setup_logging()
    
    logger.info("Initialising resources...")
    app.state.ocr_engine = TesseractOCREngine(config_path="config/ocr.yaml")

    classifier_config = load_yaml_config("config/document_classifier.yaml")
    app.state.classifier = DocumentClassifier(classifier_config)

    app.state.preprocessing_config = load_yaml_config("config/preprocessing.yaml")
    logger.info("Resources initialised; service ready. Begin by sending documents to /ocr.")
    yield
    logger.info("Server closing...")


app = FastAPI(lifespan=lifespan)
app.include_router(router)
