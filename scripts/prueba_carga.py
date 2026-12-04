"""Prueba de desempeño y escalabilidad de la API: latencia, rendimiento con usuarios concurrentes y memoria.

Levanta la API en un proceso aparte (python -m asistente.servidor), le manda los 43 turnos de las conversaciones del
Avance 1 y fotos de ejemplo con 1, 4, 8 y 16 clientes a la vez, y mide p50/p95, solicitudes por segundo y la memoria
del proceso del servidor. Guarda todo en un JSON.

Uso, desde la raíz del repositorio:
    python scripts/prueba_carga.py resultados/prueba_carga.json [--foto datos/fotos_demo/01_ignition_coil.jpg]
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import requests


def memoria_kb(pid, campo):
    with open(f"/proc/{pid}/status") as f:
        for linea in f:
            if linea.startswith(campo + ":"):
                return int(linea.split()[1])
    return None


def pct(v, q):
    v = sorted(v)
    k = (len(v) - 1) * q / 100
    i = int(k)
    return round(v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (k - i), 1)


def ronda(url, trabajos, clientes):
    """trabajos: lista de funciones que hacen una solicitud y devuelven su código. Mide la latencia de cada una."""
    lat, codigos = [], []

    def uno(f):
        t = time.perf_counter()
        codigo = f()
        return (time.perf_counter() - t) * 1000, codigo
    inicio = time.perf_counter()
    with ThreadPoolExecutor(max_workers=clientes) as ex:
        for ms, c in ex.map(uno, trabajos):
            lat.append(ms)
            codigos.append(c)
    dur = time.perf_counter() - inicio
    return {"clientes": clientes, "solicitudes": len(lat), "segundos": round(dur, 2),
            "por_segundo": round(len(lat) / dur, 1), "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95),
            "max_ms": round(max(lat), 1), "media_ms": round(statistics.mean(lat), 1),
            "errores": sum(1 for c in codigos if c != 200)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("salida")
    ap.add_argument("--foto", default=None)
    ap.add_argument("--puerto", type=int, default=5077)
    ap.add_argument("--hilos", type=int, default=8)
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.puerto}"
    with open("pruebas/conversaciones.json", encoding="utf-8") as f:
        convs = json.load(f)["funcionales"]

    t0 = time.time()
    srv = subprocess.Popen([sys.executable, "-m", "asistente.servidor", "--host", "127.0.0.1", "--puerto",
                            str(args.puerto), "--hilos", str(args.hilos)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        while True:
            try:
                salud = requests.get(url + "/api/v1/salud", timeout=2).json()
                break
            except requests.RequestException:
                if srv.poll() is not None or time.time() - t0 > 120:
                    raise RuntimeError("el servidor no arrancó: " + srv.stderr.read().decode()[-500:])
                time.sleep(0.2)
        arranque = round(time.time() - t0, 2)
        rss_arranque = memoria_kb(srv.pid, "VmRSS")
        print(f"Servidor listo en {arranque} s · memoria {rss_arranque / 1024:.0f} MB · visión: "
              f"{salud['componentes']['vision']['disponible']}")

        def conversacion_completa():
            """Una conversación del Avance 1 entera, con su propia sesión: cada turno es una solicitud."""
            fs = []
            for c in convs:
                sesion = uuid.uuid4().hex
                for t in c["turnos"]:
                    fs.append(lambda s=sesion, x=t["usuario"]: requests.post(
                        url + "/api/v1/mensaje", json={"sesion": s, "texto": x}, timeout=30).status_code)
            return fs

        resultados = {"servidor": {"arranque_s": arranque, "memoria_arranque_mb": round(rss_arranque / 1024, 1),
                                   "hilos_waitress": args.hilos, "cpu": os.cpu_count(), "python": platform.python_version(),
                                   "vision": salud["componentes"]["vision"]["disponible"]}, "texto": [], "foto": []}
        for f in conversacion_completa()[:10]:          # calentamiento
            f()
        for clientes in (1, 4, 8, 16):
            trabajos = conversacion_completa() * (2 if clientes > 1 else 1)
            r = ronda(url, trabajos, clientes)
            resultados["texto"].append(r)
            print(f"texto · {clientes:>2} clientes: {r['solicitudes']} solicitudes, {r['por_segundo']}/s, "
                  f"p50 {r['p50_ms']} ms, p95 {r['p95_ms']} ms, errores {r['errores']}")
        if args.foto and salud["componentes"]["vision"]["disponible"]:
            datos = open(args.foto, "rb").read()

            def foto():
                return requests.post(url + "/api/v1/imagen", data={"sesion": uuid.uuid4().hex},
                                     files={"foto": ("f.jpg", datos, "image/jpeg")}, timeout=60).status_code
            foto()
            for clientes in (1, 4, 8):
                r = ronda(url, [foto] * (30 if clientes == 1 else 48), clientes)
                resultados["foto"].append(r)
                print(f"foto  · {clientes:>2} clientes: {r['solicitudes']} solicitudes, {r['por_segundo']}/s, "
                      f"p50 {r['p50_ms']} ms, p95 {r['p95_ms']} ms, errores {r['errores']}")
        resultados["servidor"]["memoria_final_mb"] = round(memoria_kb(srv.pid, "VmRSS") / 1024, 1)
        resultados["servidor"]["memoria_pico_mb"] = round(memoria_kb(srv.pid, "VmHWM") / 1024, 1)
        resultados["metricas_api"] = requests.get(url + "/api/v1/metricas", timeout=5).json()
        print(f"Memoria del servidor: final {resultados['servidor']['memoria_final_mb']} MB, pico "
              f"{resultados['servidor']['memoria_pico_mb']} MB")
    finally:
        srv.terminate()
        srv.wait(timeout=10)
    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    with open(args.salida, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=1)
    print("Resultados en", args.salida)


if __name__ == "__main__":
    main()
