"""Accesorios comunes de las pruebas. Se corren desde la raíz del repositorio: python -m pytest pruebas"""

import json
import os
import sys

import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

from asistente.vision import ClasificadorPiezas  # noqa: E402

DATOS_PRUEBA = os.path.join(RAIZ, "pruebas", "datos")


def _modelo_minimo():
    """Modelo ONNX mínimo para las pruebas (misma entrada y salida que el de piezas). Viene en base64 dentro de su JSON."""
    import base64
    import tempfile
    with open(os.path.join(DATOS_PRUEBA, "modelo_minimo.json"), encoding="utf-8") as f:
        meta = json.load(f)
    carpeta = tempfile.mkdtemp(prefix="modelo_minimo_")
    ruta = os.path.join(carpeta, "modelo_minimo.onnx")
    with open(ruta, "wb") as f:
        f.write(base64.b64decode(meta["onnx_base64"]))
    return ruta


MODELO_MINIMO = _modelo_minimo()
META_MINIMO = os.path.join(DATOS_PRUEBA, "modelo_minimo.json")


class VisionFalsa:
    """Doble del clasificador de piezas: «foto:<CLASE>:<prob>» devuelve esa clase con esa probabilidad.
    Cualquier otro contenido pasa por la validación real de ClasificadorPiezas.abrir (vacía, grande, no imagen)."""

    def __init__(self):
        with open(os.path.join(DATOS_PRUEBA, "modelo_minimo.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.clases = self.meta["clases"]
        self.indice = {c["clase"]: k for k, c in enumerate(self.clases)}

    def clasificar(self, datos):
        if datos.startswith(b"foto:"):
            _, clase, p = datos.decode().split(":")
            k, p = self.indice[clase], float(p)
            segunda = (k + 1) % len(self.clases)            # la segunda opción, siempre por debajo de la primera
            p2 = min((1 - p) * 0.6, p * 0.9)
            otras = (1 - p - p2) / (len(self.clases) - 2)
            probs = [(j, p if j == k else p2 if j == segunda else otras) for j in range(len(self.clases))]
            return sorted(probs, key=lambda x: -x[1])
        ClasificadorPiezas.abrir(datos)
        raise AssertionError("la prueba debió mandar una foto programada")


@pytest.fixture(scope="session")
def servicios_texto():
    from asistente.agente import Umbrales
    from asistente.pln import ModeloIntenciones
    from asistente.servidor import EXACTITUD_TEXTO_ESPERADA, Servicios
    from asistente_fase1 import BaseConocimiento
    base, catalogo = BaseConocimiento().leer()
    pln = ModeloIntenciones(base)
    return Servicios(base, catalogo, pln, None, Umbrales(), {"version": "pruebas",
                                                              "exactitud_texto_esperada": EXACTITUD_TEXTO_ESPERADA})


@pytest.fixture
def vision_falsa():
    return VisionFalsa()


@pytest.fixture
def agente(servicios_texto, vision_falsa):
    from asistente.agente import AgenteHibrido
    s = servicios_texto
    return AgenteHibrido(s.base, s.catalogo, s.pln, vision_falsa, s.umbrales)


@pytest.fixture
def cliente(servicios_texto, vision_falsa):
    from dataclasses import replace
    from asistente.api import crear_app
    return crear_app(replace(servicios_texto, vision=vision_falsa)).test_client()


@pytest.fixture
def cliente_sin_vision(servicios_texto):
    from dataclasses import replace
    from asistente.api import crear_app
    return crear_app(replace(servicios_texto, vision=None, info={**servicios_texto.info,
                                                               "error_vision": "sin modelo"})).test_client()
