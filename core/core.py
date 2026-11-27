import logging

from fastapi.exceptions import RequestValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse

from starlette.exceptions import HTTPException as StarletteHTTPException

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def handle_http_error(request: Request, exc: StarletteHTTPException):
    logger.warning("Request %s %s failed: %s", request.method, request.url.path, exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": f"HTTP_{exc.status_code}",
            "message": str(exc.detail),
            "details": None,
        },
        headers=exc.headers,
    )

async def handle_validation_error(request: Request, exc: RequestValidationError):
    logger.warning("Request %s %s failed validation", request.method, request.url.path)
    errors = []

    for error in exc.errors():
        errors.append({
            "field": list(error["loc"]),
            "message": error["msg"],
        })

    return JSONResponse(
        status_code=422,
        content={
            "code": "VALIDATION_ERROR",
            "message": "Ошибка в данных запроса",
            "details": errors,
        },
    )
