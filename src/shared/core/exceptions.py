from typing import Any

from fastapi import status


class SharedException(Exception):
    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        error_code: str = "BAD_REQUEST",
        errors: Any | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.errors = errors


class NotFoundException(SharedException):
    def __init__(self, message: str = "리소스를 찾을 수 없습니다.", errors: Any | None = None):
        super().__init__(message, status.HTTP_404_NOT_FOUND, "NOT_FOUND", errors)


class ConflictException(SharedException):
    def __init__(self, message: str, errors: Any | None = None):
        super().__init__(message, status.HTTP_409_CONFLICT, "CONFLICT", errors)
