"""Monitoreo básico: bitácora en JSON (una línea por evento) y métricas en memoria que expone /api/v1/metricas.

Por privacidad, la bitácora no guarda el texto de los mensajes ni las fotos: sólo su tamaño, la decisión del agente y
los tiempos. LOG_TEXTO=1 lo cambia, para depurar en un entorno propio.
"""

import json
import logging
import os
import sys
import threading
import time
from collections import Counter, defaultdict, deque


class FormatoJSON(logging.Formatter):
    def format(self, registro):
        datos = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(registro.created)) + "Z",
                 "nivel": registro.levelname, "evento": registro.getMessage()}
        datos.update(getattr(registro, "datos", {}))
        if registro.exc_info:
            datos["excepcion"] = self.formatException(registro.exc_info)
        return json.dumps(datos, ensure_ascii=False)


def bitacora(nombre="asistente"):
    log = logging.getLogger(nombre)
    if not log.handlers:
        manejador = logging.StreamHandler(sys.stdout)
        manejador.setFormatter(FormatoJSON())
        log.addHandler(manejador)
        log.setLevel(os.environ.get("NIVEL_LOG", "INFO"))
        log.propagate = False
    return log


GUARDAR_TEXTO = os.environ.get("LOG_TEXTO") == "1"


def percentil(valores, q):
    if not valores:
        return None
    v = sorted(valores)
    k = (len(v) - 1) * q / 100
    i = int(k)
    return round(v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (k - i), 1)


class Monitor:
    """Contadores y latencias de la API y de las decisiones del agente (las últimas 1,000 por ruta)."""

    def __init__(self):
        self._candado = threading.Lock()
        self.inicio = time.time()
        self.solicitudes = Counter()
        self.codigos = Counter()
        self.errores = Counter()
        self.latencias = defaultdict(lambda: deque(maxlen=1000))
        self.acciones = Counter()
        self.capas = Counter()
        self.intenciones = Counter()
        self.escalamientos = 0
        self.turnos = 0
        self.confianza_foto = deque(maxlen=1000)

    def registrar_solicitud(self, ruta, codigo, ms):
        with self._candado:
            self.solicitudes[ruta] += 1
            self.codigos[str(codigo)] += 1
            self.latencias[ruta].append(ms)
            if codigo >= 400:
                self.errores[f"{ruta} {codigo}"] += 1

    def registrar_turno(self, res):
        with self._candado:
            self.turnos += 1
            self.acciones[res["accion"]] += 1
            self.capas[res["capa"]] += 1
            if res.get("intencion"):
                self.intenciones[res["intencion"]] += 1
            if res.get("escalar"):
                self.escalamientos += 1
            if res.get("pieza") and res.get("confianza") is not None:
                self.confianza_foto.append(res["confianza"])

    def foto(self):
        with self._candado:
            t = max(self.turnos, 1)
            return {
                "activo_desde_s": round(time.time() - self.inicio),
                "solicitudes": dict(self.solicitudes), "codigos": dict(self.codigos), "errores": dict(self.errores),
                "latencia_ms": {r: {"n": len(v), "p50": percentil(v, 50), "p95": percentil(v, 95), "max": max(v)}
                                for r, v in self.latencias.items() if v},
                "turnos": self.turnos,
                "acciones": dict(self.acciones), "capas": dict(self.capas), "intenciones": dict(self.intenciones),
                "tasa_fallback": round(self.acciones["fallback"] / t, 4),
                "tasa_confirmacion": round((self.acciones["confirmar"] + self.acciones["confirmar_foto"]) / t, 4),
                "tasa_escalamiento": round(self.escalamientos / t, 4),
                "confianza_media_fotos": round(sum(self.confianza_foto) / len(self.confianza_foto), 4)
                if self.confianza_foto else None,
            }
