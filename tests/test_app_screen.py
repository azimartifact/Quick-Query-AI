"""Opens the real Streamlit app in the background and checks that the screen loads and a starter works.

Uses Streamlit's built-in AppTest. The document search is replaced by a fake one, so there are no
model downloads and no API keys are needed.
"""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


class FakeRAG:
    def __init__(self, *args, **kwargs):
        pass

    def list_documents(self):
        return [{"name": "employee_handbook.pdf", "pages": 5, "chunks": 6}]

    def search(self, query, k=4):
        return [{"source": "employee_handbook.pdf", "page": 3, "score": 0.9,
                 "text": "Up to 5 unused PTO days may be carried over to the next year."}]

    def index_pdf(self, *args, **kwargs):
        return 0

    def delete_document(self, *args, **kwargs):
        return None

    def reset(self, *args, **kwargs):
        return None


@pytest.fixture
def app(monkeypatch):
    sys.path.insert(0, str(ROOT))
    import backend.rag_manager as rag_manager
    monkeypatch.setattr(rag_manager, "RAGManager", FakeRAG)
    at = AppTest.from_file(APP, default_timeout=90)
    at.run()
    return at


def test_screen_loads_without_errors(app):
    assert not app.exception
    text = " ".join(m.value for m in app.markdown)
    assert "QuickQuery AI" in text
    assert "Text-to-SQL" in text


def test_sidebar_has_the_three_selectors(app):
    labels = [s.label for s in app.sidebar.selectbox]
    assert labels[:3] == ["LLM", "API KEY", "DATABASE"]


def test_starter_buttons_are_shown(app):
    keys = [b.key for b in app.button]
    assert any(k and k.startswith("chip_") for k in keys)
    assert len([k for k in keys if k and k.startswith("chip_")]) == 3


def test_clicking_a_starter_gives_an_instant_answer(app):
    chip = next(b for b in app.button if b.key and b.key.startswith("chip_SQL only"))
    chip.click().run()
    assert not app.exception
    messages = app.session_state["messages"]
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
