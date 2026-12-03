"""API REST (Flask) que expone los servicios de inferencia del asistente.

Rutas (todas devuelven JSON; los errores, {"error": {"codigo", "mensaje", "id_solicitud"}}):

  GET  /api/v1/salud               estado de cada componente (PLN, visión, agente)
  POST /api/v1/mensaje             turno de texto en una conversación: {"sesion", "texto"}
  POST /api/v1/imagen              turno con foto (multipart: "sesion" y "foto")
  POST /api/v1/sesion/reiniciar    borra el estado de una conversación: {"sesion"}
  POST /api/v1/intencion           sólo el clasificador de intenciones (sin estado): {"texto"}
  POST /api/v1/pieza               sólo el clasificador de piezas (sin estado; multipart "foto")
  GET  /api/v1/metricas            contadores, latencias y decisiones del agente
"""

import re
import threading
import time
import uuid
from collections import OrderedDict

from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

from asistente.agente import AgenteHibrido
from asistente.monitoreo import GUARDAR_TEXTO, Monitor, bitacora
from asistente.vision import ErrorImagen, MAX_BYTES

MAX_TEXTO = 500
SESION_VALIDA = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
log = bitacora()


class ErrorAPI(Exception):
    def __init__(self, codigo, mensaje):
        super().__init__(mensaje)
        self.codigo, self.mensaje = codigo, mensaje


class GestorSesiones:
    """Un agente por conversación, en memoria, con caducidad por inactividad y un tope de conversaciones."""

    def __init__(self, crear_agente, max_sesiones=500, caducidad_s=1800):
        self.crear_agente, self.max, self.caducidad = crear_agente, max_sesiones, caducidad_s
        self._sesiones = OrderedDict()            # sesion → [agente, último uso, candado]
        self._candado = threading.Lock()

    def obtener(self, sesion):
        ahora = time.time()
        with self._candado:
            for s in [s for s, (_, t, _) in self._sesiones.items() if ahora - t > self.caducidad]:
                del self._sesiones[s]
            if sesion not in self._sesiones:
                while len(self._sesiones) >= self.max:
                    self._sesiones.popitem(last=False)        # se va la menos reciente
                self._sesiones[sesion] = [self.crear_agente(), ahora, threading.Lock()]
            entrada = self._sesiones[sesion]
            entrada[1] = ahora
            self._sesiones.move_to_end(sesion)
            return entrada[0], entrada[2]

    def reiniciar(self, sesion):
        with self._candado:
            return self._sesiones.pop(sesion, None) is not None

    def __len__(self):
        return len(self._sesiones)


def crear_app(servicios):
    """servicios: base, catalogo, pln, vision (o None), umbrales, info (dict con versiones y errores de carga)."""
    app = Flask("asistente_refacciones")
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 64 * 1024
    app.json.ensure_ascii = False
    monitor = Monitor()
    sesiones = GestorSesiones(lambda: AgenteHibrido(servicios.base, servicios.catalogo, servicios.pln, servicios.vision,
                                                    servicios.umbrales))
    app.extensions["monitor"], app.extensions["sesiones"] = monitor, sesiones

    # --- utilidades ----------------------------------------------------------------------------------------------
    def json_entrada():
        datos = request.get_json(silent=True)
        if not isinstance(datos, dict):
            raise ErrorAPI(400, "El cuerpo debe ser JSON, por ejemplo {\"sesion\": \"…\", \"texto\": \"…\"}.")
        return datos

    def sesion_de(valor):
        if not isinstance(valor, str) or not SESION_VALIDA.match(valor):
            raise ErrorAPI(400, "Falta la sesión o no es válida (8 a 64 letras, números, guion o guion bajo).")
        return valor

    def texto_de(datos):
        texto = datos.get("texto")
        if not isinstance(texto, str) or not texto.strip():
            raise ErrorAPI(400, "Falta el texto del mensaje.")
        if len(texto) > MAX_TEXTO:
            raise ErrorAPI(400, f"El mensaje tiene {len(texto)} caracteres; el máximo es {MAX_TEXTO}.")
        return texto

    def foto_de():
        archivo = request.files.get("foto")
        if archivo is None:
            raise ErrorAPI(400, "Falta la foto (campo «foto» de un formulario multipart).")
        return archivo.read()

    def vision_disponible():
        if servicios.vision is None:
            raise ErrorAPI(503, "El clasificador de piezas no está disponible en este momento; "
                                "puedes escribir el nombre de la pieza.")

    def turno(sesion, **entrada):
        agente, candado = sesiones.obtener(sesion)
        with candado:
            res = agente.atender(**entrada)
        monitor.registrar_turno(res)
        g.extra.update({"sesion": sesion[:8], "accion": res["accion"], "intencion": res["intencion"],
                        "capa": res["capa"], "confianza": res["confianza"]})
        return res

    # --- ciclo de cada solicitud ----------------------------------------------------------------------------------
    @app.before_request
    def antes():
        g.id = uuid.uuid4().hex[:12]
        g.t0 = time.perf_counter()
        g.extra = {}

    @app.after_request
    def despues(resp):
        ms = round((time.perf_counter() - g.t0) * 1000, 1)
        ruta = request.url_rule.rule if request.url_rule else "(sin ruta)"
        monitor.registrar_solicitud(ruta, resp.status_code, ms)
        resp.headers["X-Id-Solicitud"] = g.id
        datos = {"id": g.id, "metodo": request.method, "ruta": ruta, "codigo": resp.status_code, "ms": ms, **g.extra}
        if request.content_length:
            datos["bytes_entrada"] = request.content_length
        log.info("solicitud", extra={"datos": datos})
        return resp

    def error_json(codigo, mensaje):
        return jsonify({"error": {"codigo": codigo, "mensaje": mensaje, "id_solicitud": getattr(g, "id", None)}}), codigo

    @app.errorhandler(ErrorAPI)
    def _error_api(e):
        g.extra = {**getattr(g, "extra", {}), "error": e.mensaje}
        return error_json(e.codigo, e.mensaje)

    @app.errorhandler(ErrorImagen)
    def _error_imagen(e):
        g.extra = {**getattr(g, "extra", {}), "error": str(e)}
        return error_json(e.codigo, str(e))

    @app.errorhandler(HTTPException)
    def _error_http(e):
        mensajes = {404: "Esa ruta no existe en la API.", 405: "Método no permitido en esta ruta.",
                    413: f"El archivo es demasiado grande; el máximo es {MAX_BYTES // 1024 // 1024} MB."}
        return error_json(e.code, mensajes.get(e.code, e.description))

    @app.errorhandler(Exception)
    def _error_interno(e):
        log.error("error_interno", exc_info=e, extra={"datos": {"id": getattr(g, "id", None)}})
        return error_json(500, "Ocurrió un error interno; ya quedó registrado. Intenta de nuevo.")

    # --- rutas ------------------------------------------------------------------------------------------------------
    @app.get("/api/v1/salud")
    def salud():
        vision = {"disponible": servicios.vision is not None}
        if servicios.vision is None:
            vision["motivo"] = servicios.info.get("error_vision", "sin modelo")
        else:
            vision.update({"clases": len(servicios.vision.clases),
                           "exactitud_prueba": servicios.vision.meta.get("prueba", {}).get("exactitud")})
        esperada = servicios.info.get("exactitud_texto_esperada")
        pln = {"disponible": True, "exactitud_prueba": round(servicios.pln.exactitud_prueba, 4),
               "coincide_con_fase2": esperada is None or abs(servicios.pln.exactitud_prueba - esperada) < 1e-9}
        estado = "ok" if vision["disponible"] and pln["coincide_con_fase2"] else "degradado"
        u = servicios.umbrales
        return jsonify({"estado": estado, "componentes": {
            "pln": pln, "vision": vision,
            "agente": {"tipo": "híbrido (reactivo + deliberativo)", "umbral_actuar": u.actuar, "margen": u.margen,
                       "umbral_confirmar": u.confirmar, "umbral_imagen": u.imagen}},
            "sesiones_activas": len(sesiones), "version": servicios.info.get("version"),
            "arranque_s": servicios.info.get("arranque_s")})

    @app.post("/api/v1/mensaje")
    def mensaje():
        datos = json_entrada()
        sesion = sesion_de(datos.get("sesion"))
        texto = texto_de(datos)
        g.extra.update({"largo_texto": len(texto), **({"texto": texto} if GUARDAR_TEXTO else {})})
        res = turno(sesion, texto=texto)
        return jsonify({"id_solicitud": g.id, "sesion": sesion, **res})

    @app.post("/api/v1/imagen")
    def imagen():
        sesion = sesion_de(request.form.get("sesion"))
        vision_disponible()
        datos = foto_de()
        res = turno(sesion, imagen=datos)
        return jsonify({"id_solicitud": g.id, "sesion": sesion, **res})

    @app.post("/api/v1/sesion/reiniciar")
    def reiniciar():
        sesion = sesion_de(json_entrada().get("sesion"))
        return jsonify({"sesion": sesion, "reiniciada": sesiones.reiniciar(sesion)})

    @app.post("/api/v1/intencion")
    def intencion():
        texto = texto_de(json_entrada())
        probs = servicios.pln.probabilidades(texto)
        return jsonify({"intenciones": [{"intencion": i, "probabilidad": round(p, 4)} for i, p in probs[:5]],
                        "terminos_conocidos": servicios.pln.terminos_conocidos(texto),
                        "texto_procesado": servicios.pln.pre.procesar(texto)})

    @app.post("/api/v1/pieza")
    def pieza():
        vision_disponible()
        probs = servicios.vision.clasificar(foto_de())
        clases = servicios.vision.clases
        return jsonify({"predicciones": [{**clases[k], "probabilidad": round(p, 4)} for k, p in probs[:5]]})

    @app.get("/api/v1/metricas")
    def metricas():
        return jsonify({**monitor.foto(), "sesiones_activas": len(sesiones)})

    return app
