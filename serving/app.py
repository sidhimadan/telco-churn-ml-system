"""Local serving: verified startup, explicit readiness and sanitized failures.

From the repository root:
conda run --no-capture-output -n telco-churn python -m uvicorn serving.app:app \
    --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
No datasets, fitting, model reconstruction, persistent logs or external telemetry.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.inference import predict_customer
from serving.schemas import CustomerRequest, ErrorResponse, HealthResponse, PredictionResponse
from src.data_pipeline import FEATURE_COLUMNS
from src.verify_artifact import load_verified_artifact


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("telco_api")
LOGGER.setLevel(logging.INFO)
if not LOGGER.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    LOGGER.addHandler(handler)


def _error(status: int, code: str, message: str, details: list | None = None) -> JSONResponse:
    information = {"code": code, "message": message}
    if details is not None:
        information["details"] = details
    return JSONResponse(status_code=status, content={"error": information})


def create_app(artifact_dir: Path | None = None) -> FastAPI:
    directory = ROOT / "artifacts" if artifact_dir is None else Path(artifact_dir)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.pipeline = None
        application.state.model_metadata = None
        LOGGER.info("model_startup status=loading")
        try:
            pipeline, metadata = load_verified_artifact(directory / "model_pipeline.joblib", directory / "model_metadata.json")
        except Exception as error:
            # An unready service is deliberately observable; never fall back to
            # another artifact or log a raw exception that could contain paths.
            LOGGER.error("model_startup status=not_ready category=%s", type(error).__name__)
        else:
            application.state.pipeline = pipeline
            application.state.model_metadata = metadata
            LOGGER.info("model_startup status=ready model_version=%s", metadata["model_version"])
        try:
            yield
        finally:
            application.state.pipeline = None
            application.state.model_metadata = None
            LOGGER.info("model_shutdown status=not_ready")

    application = FastAPI(
        title="Telco Churn Prediction API", version="1.0.0", debug=False, lifespan=lifespan,
        description="Single-customer inference. Scores are not calibrated real-world risks; all-null records may be unreliable.",
        telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False},
    )
    application.state.pipeline = None
    application.state.model_metadata = None

    @application.middleware("http")
    async def log_request(request: Request, call_next):
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            # Use registered route templates, never raw URLs, query strings or IDs.
            name = route.path if route is not None else "unmatched"
            LOGGER.info("request_completed method=%s route=%s status=%d application_ms=%.3f",
                        request.method, name, status, (perf_counter() - started) * 1000)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        messages = {
            "missing": "Field is required.",
            "extra_forbidden": "Unexpected request fields are not allowed.",
            "json_invalid": "Malformed JSON body.",
            "value_error": "Values must satisfy the documented numerical and categorical rules.",
            "finite_number": "Numerical values must be finite.",
        }
        details = []
        for item in error.errors():
            field = next((part for part in item["loc"] if part in [*FEATURE_COLUMNS, "customerID"]), None)
            detail = {"field": f"body.{field}" if field else "body",
                      "message": messages.get(item["type"], "Invalid value; follow the documented field rules.")}
            if detail not in details:
                details.append(detail)
        return _error(422, "validation_error", "Request validation failed.", details)

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception):
        LOGGER.error("request_failed category=%s", type(error).__name__)
        return _error(500, "internal_error", "The request could not be completed.")

    @application.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    def health(request: Request):
        metadata = request.app.state.model_metadata
        ready = request.app.state.pipeline is not None and metadata is not None
        response = HealthResponse(status="ready" if ready else "not_ready", model_ready=ready,
                                  model=metadata["model"] if ready else None,
                                  model_version=metadata["model_version"] if ready else None)
        return JSONResponse(status_code=200 if ready else 503, content=response.model_dump())

    @application.post("/predict", response_model=PredictionResponse,
                      responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
    def predict(customer: CustomerRequest, request: Request):
        pipeline, metadata = request.app.state.pipeline, request.app.state.model_metadata
        if pipeline is None or metadata is None:
            return _error(503, "model_unavailable", "The prediction model is not ready.")
        try:
            return predict_customer(customer, pipeline, metadata)
        except Exception as error:
            LOGGER.error("prediction_failed category=%s", type(error).__name__)
            return _error(500, "inference_error", "A prediction could not be produced.")

    return application


app = create_app()
