"""FastAPI application entrypoint and startup resource initialization."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes import router
from src.api.pipeline.ocr_pipeline import OCRPipeline
from src.classification.document_classifier import DocumentClassifier
from src.ocr.engine.build import build_ocr_engine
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

    ocr_config = load_yaml_config("config/ocr.yaml")
    app.state.ocr_engine = build_ocr_engine(ocr_config)

    classifier_config = load_yaml_config("config/document_classifier.yaml")
    app.state.classifier = DocumentClassifier(classifier_config)

    app.state.preprocessing_config = load_yaml_config("config/preprocessing.yaml")
    app.state.ocr_pipeline = OCRPipeline(
        ocr_engine=app.state.ocr_engine,
        classifier=app.state.classifier,
        preprocessing_config=app.state.preprocessing_config,
        document_loading_config=ocr_config.get("ocr", {}).get("document_loading", {}),
    )

    logger.info("Resources initialised; service ready. Begin by sending documents to /ocr.")
    yield
    logger.info("Server closing...")


app = FastAPI(lifespan=lifespan)
app.include_router(router)
