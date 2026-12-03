"""Arranque del servidor: bajar el modelo de su versión publicada y comprobar su huella."""

import functools
import hashlib
import http.server
import json
import logging
import os
import shutil
import threading

import pytest

from asistente.servidor import asegurar_modelo
from conftest import MODELO_MINIMO

LOG = logging.getLogger("pruebas")


@pytest.fixture
def servidor_de_archivos(tmp_path):
    carpeta = tmp_path / "publicado"
    carpeta.mkdir()
    shutil.copy(MODELO_MINIMO, carpeta / "piezas.onnx")
    manejador = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(carpeta))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), manejador)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/piezas.onnx"
    srv.shutdown()


def metadatos(tmp_path, url, md5):
    ruta = tmp_path / "piezas.json"
    ruta.write_text(json.dumps({"tamano": 224, "clases": [], "url": url, "md5_onnx": md5}))
    return str(ruta)


def md5_minimo():
    return hashlib.md5(open(MODELO_MINIMO, "rb").read()).hexdigest()


def test_baja_el_modelo_y_comprueba_su_md5(tmp_path, servidor_de_archivos):
    destino = str(tmp_path / "piezas.onnx")
    assert asegurar_modelo(destino, metadatos(tmp_path, servidor_de_archivos, md5_minimo()), LOG) == "descargado"
    assert hashlib.md5(open(destino, "rb").read()).hexdigest() == md5_minimo()
    assert asegurar_modelo(destino, metadatos(tmp_path, servidor_de_archivos, md5_minimo()), LOG) == "local"


def test_md5_distinto_no_deja_el_archivo(tmp_path, servidor_de_archivos):
    destino = str(tmp_path / "piezas.onnx")
    with pytest.raises(ValueError, match="md5"):
        asegurar_modelo(destino, metadatos(tmp_path, servidor_de_archivos, "0" * 32), LOG)
    assert not os.path.exists(destino) and not os.path.exists(destino + ".descarga")


def test_sin_url_ni_archivo(tmp_path):
    with pytest.raises(FileNotFoundError):
        asegurar_modelo(str(tmp_path / "no.onnx"), metadatos(tmp_path, None, "x"), LOG)


def test_sin_modelo_la_api_arranca_sin_fotos(tmp_path):
    from asistente.servidor import cargar_servicios
    s = cargar_servicios(str(tmp_path / "no.onnx"), metadatos(tmp_path, None, "x"))
    assert s.vision is None and "FileNotFoundError" in s.info["error_vision"]
