"""Arranque de la API: carga los componentes una vez y sirve la app Flask con waitress.

- Dentro de Streamlit (despliegue en Streamlit Community Cloud): iniciar_en_hilo() levanta la API en 127.0.0.1 en un hilo
  aparte del mismo proceso; la interfaz la consume por HTTP como a cualquier otra API.
- Sola (Colab, una PC o un servidor): python -m asistente.servidor --puerto 5000. Con Cloudflare Tunnel queda pública.
"""

import argparse
import os
import socket
import sys
import threading
import time
from dataclasses import dataclass, field

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)

VERSION = "proyecto-final-1.0"
EXACTITUD_TEXTO_ESPERADA = 90 / 105   # la del modelo calibrado de la fase 2 en sus 105 frases de prueba (sección 13)


@dataclass
class Servicios:
    base: dict
    catalogo: dict
    pln: object
    vision: object
    umbrales: object
    info: dict = field(default_factory=dict)


def asegurar_archivo(ruta, url, md5_esperado, log):
    """Baja un archivo publicado (una versión de GitHub) si no está en disco, y comprueba su md5 antes de dejarlo."""
    if os.path.exists(ruta):
        return "local"
    if not url:
        raise FileNotFoundError(f"No está {ruta} y no hay de dónde bajarlo")
    import hashlib
    import requests
    inicio = time.time()
    temporal = ruta + ".descarga"
    h = hashlib.md5()
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(temporal, "wb") as f:
            for bloque in r.iter_content(1 << 20):
                f.write(bloque)
                h.update(bloque)
    if h.hexdigest() != md5_esperado:
        os.remove(temporal)
        raise ValueError(f"Lo bajado de {url} no tiene el md5 esperado ({h.hexdigest()} ≠ {md5_esperado})")
    os.replace(temporal, ruta)
    log.info("archivo_descargado", extra={"datos": {"url": url, "s": round(time.time() - inicio, 1),
                                                    "mb": round(os.path.getsize(ruta) / 1e6, 1)}})
    return "descargado"


def asegurar_modelo(ruta_modelo, ruta_meta, log):
    """El modelo (94 MB) no va en el repositorio: GitHub no acepta archivos de más de 100 MB por git y conviene versionarlo
    aparte. Si no está en disco, se baja de la URL de sus metadatos y se comprueba su md5."""
    import json
    with open(ruta_meta, encoding="utf-8") as f:
        meta = json.load(f)
    return asegurar_archivo(ruta_modelo, os.environ.get("URL_MODELO_PIEZAS") or meta.get("url"), meta.get("md5_onnx"), log)


def asegurar_fotos_demo(carpeta=os.path.join(RAIZ, "datos", "fotos_demo"),
                        ruta_meta=os.path.join(RAIZ, "modelos", "piezas_resnet50.json")):
    """Las fotos de ejemplo de la interfaz: si no están, se bajan como zip de la misma versión publicada que el modelo."""
    import json
    import zipfile
    from asistente.monitoreo import bitacora
    if os.path.exists(os.path.join(carpeta, "fotos_demo.json")):
        return carpeta
    with open(ruta_meta, encoding="utf-8") as f:
        meta = json.load(f)
    ruta_zip = carpeta + ".zip"
    asegurar_archivo(ruta_zip, meta.get("url_fotos_demo"), meta.get("md5_fotos_demo"), bitacora())
    with zipfile.ZipFile(ruta_zip) as z:
        z.extractall(carpeta)
    return carpeta


def cargar_servicios(ruta_modelo=None, ruta_meta=None):
    """Carga la base, el catálogo, el clasificador de intenciones y, si está, el de piezas. Corre desde la raíz del repo."""
    from asistente.monitoreo import bitacora
    log = bitacora()
    inicio = time.time()
    cwd = os.getcwd()
    os.chdir(RAIZ)
    try:
        from asistente.agente import Umbrales
        from asistente.pln import ModeloIntenciones
        from asistente_fase1 import BaseConocimiento
        base, catalogo = BaseConocimiento().leer()
        pln = ModeloIntenciones(base)
        info = {"version": VERSION, "exactitud_texto_esperada": EXACTITUD_TEXTO_ESPERADA}
        vision = None
        ruta_modelo = ruta_modelo or os.environ.get("MODELO_PIEZAS", "modelos/piezas_resnet50.onnx")
        ruta_meta = ruta_meta or os.environ.get("META_PIEZAS", "modelos/piezas_resnet50.json")
        try:
            from asistente.vision import ClasificadorPiezas
            info["origen_modelo"] = asegurar_modelo(ruta_modelo, ruta_meta, log)
            vision = ClasificadorPiezas(ruta_modelo, ruta_meta)
        except Exception as e:          # la API arranca sin fotos y lo dice en /salud
            info["error_vision"] = f"{type(e).__name__}: {e}"
            log.warning("vision_no_disponible", extra={"datos": {"motivo": info["error_vision"]}})
        info["arranque_s"] = round(time.time() - inicio, 2)
        log.info("servicios_listos", extra={"datos": {"arranque_s": info["arranque_s"], "vision": vision is not None,
                                                      "exactitud_texto": round(pln.exactitud_prueba, 4)}})
        return Servicios(base, catalogo, pln, vision, Umbrales(), info)
    finally:
        os.chdir(cwd)


def puerto_libre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def iniciar_en_hilo(servicios=None, host="127.0.0.1", puerto=None, hilos=8, espera_s=60):
    """Levanta la API en un hilo de fondo y espera a que /salud conteste. Devuelve (url_base, servidor)."""
    import requests
    from waitress import create_server
    from asistente.api import crear_app
    servicios = servicios or cargar_servicios()
    puerto = puerto or puerto_libre()
    servidor = create_server(crear_app(servicios), host=host, port=puerto, threads=hilos)
    threading.Thread(target=servidor.run, name="api-flask", daemon=True).start()
    url = f"http://{host}:{puerto}"
    limite = time.time() + espera_s
    while True:
        try:
            if requests.get(url + "/api/v1/salud", timeout=2).status_code == 200:
                return url, servidor
        except requests.RequestException:
            pass
        if time.time() > limite:
            raise RuntimeError(f"La API no contestó en {espera_s} s en {url}")
        time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(description="API REST del asistente de refacciones")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--puerto", type=int, default=int(os.environ.get("PORT", 5000)))
    ap.add_argument("--hilos", type=int, default=8)
    args = ap.parse_args()
    from waitress import serve
    from asistente.api import crear_app
    serve(crear_app(cargar_servicios()), host=args.host, port=args.puerto, threads=args.hilos)


if __name__ == "__main__":
    main()
