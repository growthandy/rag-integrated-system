from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from shared.core.exceptions import SharedException
from shared.core.logger import get_logger
from shared.core.schemas import APIResponse

logger = get_logger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(SharedException)
    async def shared_exception_handler(request: Request, exc: SharedException) -> JSONResponse:
        logger.warning("비즈니스 예외 [%s] %s (%s)", exc.error_code, exc.message, request.url.path)
        body = APIResponse.fail(exc.message, exc.error_code, exc.errors)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump(mode="json"))

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors: dict[str, list[str]] = {}
        for err in exc.errors():
            field = ".".join(str(part) for part in err["loc"] if part != "body") or "non_field_errors"
            errors.setdefault(field, []).append(err["msg"])
        logger.warning("입력 검증 실패 (%s): %s", request.url.path, errors)
        body = APIResponse.fail("요청 입력값 검증에 실패했습니다.", "REQUEST_VALIDATION_ERROR", errors)
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content=body.model_dump(mode="json"))

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("미처리 시스템 오류 (%s)", request.url.path)
        body = APIResponse.fail("서버 내부 오류가 발생했습니다.", "INTERNAL_SERVER_ERROR")
        return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=body.model_dump(mode="json"))
