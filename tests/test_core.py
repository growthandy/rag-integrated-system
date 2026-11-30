from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from shared.core.exception_handlers import register_exception_handlers
from shared.core.exceptions import NotFoundException
from shared.core.schemas import APIResponse
from shared.core.vector_store import raw_dsn


class Item(BaseModel):
    name: str = Field(min_length=1)
    price: int = Field(gt=0)


def make_client() -> TestClient:
    app = FastAPI()
    register_exception_handlers(app)

    @app.post("/items")
    def create(item: Item) -> APIResponse[Item]:
        return APIResponse.ok(item)

    @app.get("/missing")
    def missing():
        raise NotFoundException("없는 문서입니다.")

    @app.get("/boom")
    def boom():
        raise RuntimeError("secret detail")

    return TestClient(app, raise_server_exceptions=False)


def test_validation_error_maps_each_field_to_422_fail():
    res = make_client().post("/items", json={"name": "", "price": 0})
    body = res.json()
    assert res.status_code == 422
    assert body["success"] is False
    assert body["code"] == "REQUEST_VALIDATION_ERROR"
    assert set(body["errors"]) == {"name", "price"}
    assert body["data"] is None


def test_business_exception_keeps_status_and_code():
    res = make_client().get("/missing")
    assert res.status_code == 404
    assert res.json()["code"] == "NOT_FOUND"
    assert res.json()["message"] == "없는 문서입니다."


def test_unhandled_error_hides_detail_behind_500():
    res = make_client().get("/boom")
    assert res.status_code == 500
    assert res.json()["code"] == "INTERNAL_SERVER_ERROR"
    assert "secret" not in res.text


def test_ok_wraps_data():
    body = make_client().post("/items", json={"name": "a", "price": 1}).json()
    assert body["success"] is True
    assert body["data"] == {"name": "a", "price": 1}


def test_raw_dsn_strips_sqlalchemy_driver():
    assert raw_dsn("postgresql+psycopg://u:p@h:5432/db") == "postgresql://u:p@h:5432/db"
