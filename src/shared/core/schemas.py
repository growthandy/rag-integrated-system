from datetime import datetime, timezone
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class APIResponse(BaseModel, Generic[T]):
    success: bool = Field(description="처리 성공 여부")
    code: str = Field(description="성공 시 OK, 실패 시 에러 코드")
    message: str = Field(description="결과 설명")
    errors: Any | None = Field(None, description="실패 상세 (필드별 오류 등)")
    data: T | None = Field(None, description="응답 데이터")
    responded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def ok(cls, data: T | None = None, message: str = "요청이 성공적으로 처리되었습니다.", code: str = "OK") -> "APIResponse[T]":
        return cls(success=True, code=code, message=message, data=data)

    @classmethod
    def fail(cls, message: str, code: str = "BAD_REQUEST", errors: Any | None = None) -> "APIResponse[None]":
        return cls(success=False, code=code, message=message, errors=errors)
