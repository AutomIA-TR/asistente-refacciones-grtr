"""La interfaz de Streamlit de punta a punta con AppTest: levanta la API dentro del proceso y la usa por HTTP."""

import os

import pytest
from streamlit.testing.v1 import AppTest

from conftest import META_MINIMO, MODELO_MINIMO, RAIZ

APP = os.path.join(RAIZ, "streamlit_app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    monkeypatch.setenv("MODELO_PIEZAS", MODELO_MINIMO)
    monkeypatch.setenv("META_PIEZAS", META_MINIMO)
    at = AppTest.from_file(APP, default_timeout=90)
    return at.run()


def textos(at):
    return [m.markdown[0].value for m in at.chat_message if m.markdown]


def test_carga_sin_errores_y_saluda(app):
    assert not app.exception and not app.error
    assert "Asistente de refacciones GRTR" in app.title[0].value
    assert textos(app)[0].startswith("¡Hola! Soy el asistente")


def test_conversacion_y_cotizacion_en_pantalla(app):
    app.chat_input[0].set_value("busco bomba de gasolina para un tsuru 2005").run()
    app.chat_input[0].set_value("cotízame 2").run()
    assert not app.exception
    assert any("BG-2833" in t for t in textos(app))
    assert any("Total estimado: $3,660.00" in m.value for m in app.markdown)
    assert any("intención **cotizar**" in c.value for c in app.caption)


def test_boton_de_sugerencia_y_boton_de_asesor(app):
    next(b for b in app.button if b.label == "¿Qué piezas manejan?").click().run()
    assert any("bobinas de encendido (22)" in t for t in textos(app))
    next(b for b in app.button if "Hablar con un asesor" in b.label).click().run()
    assert any("Para el asesor:" in t for t in textos(app))


def test_api_caida_se_avisa_al_usuario(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")          # puerto cerrado
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("no está disponible" in e.value for e in at.error)
    at.chat_input[0].set_value("hola").run()
    assert any("No pude comunicarme con el servicio" in t for t in textos(at))
