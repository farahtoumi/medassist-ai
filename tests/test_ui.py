"""Tests de fumée de l'interface Streamlit : chaque page s'exécute sans erreur, en français et en arabe.
Une vraie API est lancée sur un port libre pendant ces tests."""
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import requests
import uvicorn

UI = Path(__file__).resolve().parents[1] / "ui"
PAGES = ["Accueil.py", "pages/1_Chatbot.py", "pages/2_Symptomes.py", "pages/3_Annotation.py", "pages/4_Dashboard.py"]


@pytest.fixture(scope="module")
def api_server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    from app.main import app
    server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).ok:
                break
        except requests.RequestException:
            time.sleep(0.1)
    os.environ["API_URL"] = f"http://127.0.0.1:{port}"
    sys.path.insert(0, str(UI))
    sys.modules.pop("common", None)
    yield
    server.should_exit = True


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("lang", ["fr", "ar"])
def test_page_runs(api_server, page, lang):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(UI / page), default_timeout=60)
    at.session_state["lang"] = lang
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_symptom_flow(api_server):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(UI / "pages/2_Symptomes.py"), default_timeout=60)
    at.run()
    at.text_area(key="sym_text").input("fièvre élevée, frissons et sueurs")
    at.button[0].click().run()
    assert set(at.session_state["sym_sel"]) == {"high_fever", "chills", "sweating"}
    at.button[1].click().run()
    assert not at.exception
    assert at.session_state["sym_result"]["predictions"][0]["disease"] == "malaria"
