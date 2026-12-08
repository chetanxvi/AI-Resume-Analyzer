"""Test bootstrap: replace the large transformer model with a lightweight stub."""
import sys
import types


class _FakeEmbedding:
    def __init__(self, values=None):
        self.values = values or [0.5, 0.5]

    def __getitem__(self, index):
        return _FakeEmbedding([float(index), 1.0])


class _FakeModel:
    def encode(self, texts, convert_to_tensor=True):
        if isinstance(texts, str):
            texts = [texts]
        return [_FakeEmbedding([0.5, 0.5]) for _ in texts]


class _FakeScore:
    def item(self):
        return 0.72


fake_st = types.ModuleType("sentence_transformers")
fake_st.SentenceTransformer = lambda *_args, **_kwargs: _FakeModel()
fake_st.util = types.SimpleNamespace(cos_sim=lambda *_args, **_kwargs: _FakeScore())
sys.modules.setdefault("sentence_transformers", fake_st)

import pytest
import app as project_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    project_app.app.config.update(TESTING=True, SECRET_KEY="test-secret", MAX_CONTENT_LENGTH=10 * 1024 * 1024)
    monkeypatch.setattr(project_app, "DATABASE_PATH", str(tmp_path / "test_history.db"))
    project_app.initialize_database()
    monkeypatch.setattr(project_app, "model", _FakeModel())
    monkeypatch.setattr(project_app, "save_history", lambda *args, **kwargs: None)
    return project_app.app.test_client()


@pytest.fixture()
def module():
    return project_app
