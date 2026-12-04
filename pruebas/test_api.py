"""Contrato de la API REST: respuestas, manejo de errores, sesiones y monitoreo."""

import io
import threading

import pytest

S = "sesion-prueba-01"


def foto(contenido):
    return {"foto": (io.BytesIO(contenido), "foto.jpg")}


def test_salud(cliente):
    r = cliente.get("/api/v1/salud")
    assert r.status_code == 200
    j = r.json
    assert j["componentes"]["pln"]["coincide_con_fase2"] and j["componentes"]["vision"]["disponible"]
    assert r.headers["X-Id-Solicitud"]


def test_salud_degradada_sin_vision(cliente_sin_vision):
    j = cliente_sin_vision.get("/api/v1/salud").json
    assert j["estado"] == "degradado" and j["componentes"]["vision"]["motivo"] == "sin modelo"


def test_conversacion_completa_por_la_api(cliente):
    pasos = [("busco bomba de gasolina para un tsuru 2005", "buscar_pieza", "BG-2833"),
             ("¿cuánto cuesta?", "precio", "$1,830.00"), ("cotízame 2", "cotizar", "$3,660.00")]
    for texto, intencion, contiene in pasos:
        r = cliente.post("/api/v1/mensaje", json={"sesion": S, "texto": texto})
        assert r.status_code == 200 and r.json["intencion"] == intencion and contiene in r.json["respuesta"]
    assert r.json["cotizacion"]["total"] == 3660.0
    assert r.json["creencias"]["vehiculo"] == "Nissan Tsuru 2005"


def test_foto_por_la_api_comparte_el_estado_del_texto(cliente):
    cliente.post("/api/v1/mensaje", json={"sesion": S, "texto": "tengo un jetta 2005"})
    r = cliente.post("/api/v1/imagen", data={"sesion": S, **foto(b"foto:IGNITION COIL:0.9")},
                     content_type="multipart/form-data")
    assert r.status_code == 200 and "BE-1126" in r.json["respuesta"] and r.json["componentes"] == ["vision", "catalogo"]


def test_las_sesiones_no_se_mezclan(cliente):
    cliente.post("/api/v1/mensaje", json={"sesion": "sesion-AAAA-1", "texto": "cotízame 2 BG-2833"})
    r = cliente.post("/api/v1/mensaje", json={"sesion": "sesion-BBBB-2", "texto": "¿cuánto es el total?"})
    assert r.json["cotizacion"]["partidas"] == []


def test_reiniciar_sesion(cliente):
    cliente.post("/api/v1/mensaje", json={"sesion": S, "texto": "cotízame 2 BG-2833"})
    assert cliente.post("/api/v1/sesion/reiniciar", json={"sesion": S}).json["reiniciada"] is True
    r = cliente.post("/api/v1/mensaje", json={"sesion": S, "texto": "¿cuánto es el total?"})
    assert r.json["cotizacion"]["partidas"] == []


@pytest.mark.parametrize("cuerpo, mensaje", [
    (None, "El cuerpo debe ser JSON"), ({"texto": "hola"}, "sesión"), ({"sesion": "corta", "texto": "hola"}, "sesión"),
    ({"sesion": S}, "Falta el texto"), ({"sesion": S, "texto": "   "}, "Falta el texto"),
    ({"sesion": S, "texto": "a" * 501}, "máximo es 500"), ({"sesion": S, "texto": 123}, "Falta el texto")])
def test_mensaje_invalido_da_400_con_explicacion(cliente, cuerpo, mensaje):
    r = cliente.post("/api/v1/mensaje", json=cuerpo) if cuerpo is not None else \
        cliente.post("/api/v1/mensaje", data="no es json", content_type="text/plain")
    assert r.status_code == 400 and mensaje in r.json["error"]["mensaje"] and r.json["error"]["id_solicitud"]


@pytest.mark.parametrize("contenido, codigo", [(b"", 400), (b"esto no es una foto", 415)])
def test_foto_invalida(cliente, contenido, codigo):
    r = cliente.post("/api/v1/imagen", data={"sesion": S, **foto(contenido)}, content_type="multipart/form-data")
    assert r.status_code == codigo


def test_foto_demasiado_grande_da_413(cliente):
    r = cliente.post("/api/v1/imagen", data={"sesion": S, **foto(b"x" * (9 * 1024 * 1024))},
                     content_type="multipart/form-data")
    assert r.status_code == 413 and "8 MB" in r.json["error"]["mensaje"]


def test_foto_sin_campo_y_sin_sesion(cliente):
    assert cliente.post("/api/v1/imagen", data={"sesion": S}, content_type="multipart/form-data").status_code == 400
    r = cliente.post("/api/v1/imagen", data=foto(b"foto:STARTER:0.9"), content_type="multipart/form-data")
    assert r.status_code == 400


def test_sin_vision_las_fotos_dan_503_y_el_texto_sigue(cliente_sin_vision):
    r = cliente_sin_vision.post("/api/v1/imagen", data={"sesion": S, **foto(b"foto:STARTER:0.9")},
                                content_type="multipart/form-data")
    assert r.status_code == 503 and "escribir el nombre de la pieza" in r.json["error"]["mensaje"]
    assert cliente_sin_vision.post("/api/v1/mensaje", json={"sesion": S, "texto": "hola"}).status_code == 200


def test_rutas_y_metodos_inexistentes(cliente):
    assert cliente.get("/api/v1/nada").status_code == 404
    assert cliente.get("/api/v1/mensaje").status_code == 405


def test_error_interno_da_500_con_referencia(servicios_texto, monkeypatch):
    from asistente.agente import AgenteHibrido
    from asistente.api import crear_app

    def falla(self, **kw):
        raise RuntimeError("falla simulada")
    monkeypatch.setattr(AgenteHibrido, "atender", falla)
    r = crear_app(servicios_texto).test_client().post("/api/v1/mensaje", json={"sesion": S, "texto": "hola"})
    assert r.status_code == 500 and r.json["error"]["id_solicitud"] and "falla simulada" not in r.json["error"]["mensaje"]


def test_servicios_sin_estado(cliente):
    j = cliente.post("/api/v1/intencion", json={"texto": "¿aceptan tarjeta?"}).json
    assert j["intenciones"][0]["intencion"] == "formas_pago" and j["terminos_conocidos"]
    j = cliente.post("/api/v1/pieza", data=foto(b"foto:WATER PUMP:0.8"), content_type="multipart/form-data").json
    assert j["predicciones"][0]["nombre"] == "bomba de agua" and j["predicciones"][0]["familia"] is None


def test_metricas_cuentan_turnos_errores_y_latencias(cliente):
    cliente.post("/api/v1/mensaje", json={"sesion": S, "texto": "qwerty zxcvb"})
    cliente.post("/api/v1/mensaje", json={"sesion": S, "texto": "hola"})
    cliente.post("/api/v1/mensaje", json={"sesion": S})
    m = cliente.get("/api/v1/metricas").json
    assert m["turnos"] == 2 and m["acciones"]["fallback"] == 1 and m["tasa_fallback"] == 0.5
    assert m["errores"]["/api/v1/mensaje 400"] == 1 and m["latencia_ms"]["/api/v1/mensaje"]["n"] == 3


def test_bitacora_no_guarda_el_texto(cliente, caplog):
    from asistente.monitoreo import FormatoJSON
    cliente.post("/api/v1/mensaje", json={"sesion": S, "texto": "mi secreto es 1234"})
    lineas = [FormatoJSON().format(r) for r in caplog.records if r.getMessage() == "solicitud"]
    assert len(lineas) == 1 and '"largo_texto": 18' in lineas[0] and "secreto" not in lineas[0]


def test_gestor_de_sesiones_caduca_y_respeta_el_tope():
    from asistente.api import GestorSesiones
    g = GestorSesiones(object, max_sesiones=3, caducidad_s=1000)
    for k in range(5):
        g.obtener(f"s{k}")
    assert len(g) == 3 and "s0" not in g._sesiones and "s4" in g._sesiones
    g.caducidad = -1
    g.obtener("nueva")
    assert len(g) == 1


def test_misma_sesion_en_paralelo_no_se_corrompe(cliente):
    errores = []

    def cotizar():
        r = cliente.post("/api/v1/mensaje", json={"sesion": "sesion-paralela", "texto": "cotízame 1 BG-2833"})
        if r.status_code != 200:
            errores.append(r.status_code)
    hilos = [threading.Thread(target=cotizar) for _ in range(10)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    r = cliente.post("/api/v1/mensaje", json={"sesion": "sesion-paralela", "texto": "¿cuánto es el total?"})
    assert not errores and r.json["cotizacion"]["partidas"][0]["cantidad"] == 10
