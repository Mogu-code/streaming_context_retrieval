import json
import pathlib
import uuid
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

SAMPLE = pathlib.Path(__file__).parent.parent / "demo" / "sample_conversation.json"


def make_settings(tmp_path, **kw) -> Settings:
    s = Settings()
    # file-backed SQLite so the real reader/writer-connection split is exercised (":memory:" is a single-connection fallback)
    s.qdrant_path, s.sqlite_path, s.data_dir = ":memory:", str(tmp_path / f"t_{uuid.uuid4().hex[:8]}.sqlite3"), str(tmp_path)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        yield c


@pytest.fixture
def sample():
    return json.loads(SAMPLE.read_text())


@pytest.fixture
def loaded(client, sample):
    sid = sample["session_id"]
    assert client.post("/sessions", json={"session_id": sid}).status_code == 201
    for m in sample["messages"]:
        r = client.post(f"/sessions/{sid}/messages?wait=true", json=m)
        assert r.status_code == 202 and r.json()["status"] == "indexed"
    return client, sample
