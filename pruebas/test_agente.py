"""Pruebas funcionales del agente híbrido: las conversaciones de los avances anteriores y cada camino de decisión."""

import json

import pytest

with open("pruebas/conversaciones.json", encoding="utf-8") as f:
    CONVERSACIONES = json.load(f)["funcionales"]


@pytest.mark.parametrize("conv", CONVERSACIONES, ids=[f"conv{c['id']}" for c in CONVERSACIONES])
def test_las_diez_conversaciones_del_avance_1(agente, conv):
    """Los 43 turnos: intención esperada y el dato que debe traer la respuesta (el mismo criterio de la fase 1)."""
    for t in conv["turnos"]:
        res = agente.atender(texto=t["usuario"])
        assert res["intencion"] == t["intencion"], (t["usuario"], res["traza"])
        assert t.get("contiene", "") in res["respuesta"], (t["usuario"], res["respuesta"])


def test_adios_lo_resuelve_la_capa_reactiva(agente):
    """Fase 2 fallaba: el clasificador no conoce la palabra; las reglas sí."""
    res = agente.atender(texto="adiós")
    assert (res["intencion"], res["capa"]) == ("despedida", "reactiva")
    assert any("no reconoció ninguna palabra" in t for t in res["traza"])


def test_total_lo_desempatan_las_reglas(agente):
    """Fase 2 fallaba: precio 33 % contra cotizar 28 %; las reglas desempatan a favor de cotizar."""
    agente.atender(texto="cotízame 2 BG-2833")
    res = agente.atender(texto="¿cuánto es el total?")
    assert res["intencion"] == "cotizar" and "Total estimado: $3,660.00" in res["respuesta"]
    assert any("desempatan" in t for t in res["traza"])


@pytest.mark.parametrize("texto", ["¿tienen balatas?", "¿tienen limpiaparabrisas?"])
def test_pieza_que_no_se_reconoce_no_se_adivina(agente, texto):
    res = agente.atender(texto=texto)
    assert res["accion"] == "fallback" and res["respuesta"].startswith("No reconozco esa pieza")


@pytest.mark.parametrize("texto", ["busco balatas para tsuru 2005", "¿cuánto cuestan los amortiguadores?"])
def test_pieza_que_no_esta_en_el_catalogo_aunque_traiga_vehiculo_o_precio(agente, texto):
    """Fase 2 respondía compatibilidad y precio; la retroalimentación del Avance 2 pidió mejorar el fuera de alcance."""
    res = agente.atender(texto=texto)
    assert res["accion"] == "fallback" and res["respuesta"].startswith("No reconozco esa pieza")


def test_sin_palabras_desconocidas_pide_la_pieza(agente):
    res = agente.atender(texto="¿le queda a mi tsuru 2005?")
    assert res["accion"] == "responder" and res["intencion"] == "compatibilidad" and "¿Qué pieza" in res["respuesta"]


def test_pieza_desconocida_no_se_confunde_con_la_pieza_en_curso(agente):
    agente.atender(texto="bomba de gasolina para tsuru 2005")
    res = agente.atender(texto="¿tienen balatas?")
    assert res["accion"] == "fallback" and res["respuesta"].startswith("No reconozco esa pieza")
    res = agente.atender(texto="¿y para un aveo 2014?")          # con vehículo sí sigue con la pieza en curso
    assert res["accion"] == "responder" and "gasolina" in res["respuesta"].lower()


def test_confirma_cuando_duda_y_actua_si_el_cliente_dice_que_si(agente):
    res = agente.atender(texto="¿puedo hacer un depósito en su cuenta?")
    assert res["accion"] == "confirmar" and res["intencion"] == "formas_pago" and "Sí" in res["sugerencias"]
    res = agente.atender(texto="sí")
    assert res["accion"] == "responder" and res["intencion"] == "formas_pago"
    assert "transferencia" in res["respuesta"]


def test_confirmacion_negada_pide_reformular(agente):
    agente.atender(texto="¿puedo hacer un depósito en su cuenta?")
    res = agente.atender(texto="no")
    assert res["accion"] == "pedir_dato" and agente.pendiente is None


def test_pide_el_vehiculo_que_falta_y_luego_responde(agente):
    agente.atender(texto="¿tienen la SO-4474?")
    res = agente.atender(texto="¿le queda?")
    assert res["accion"] == "pedir_dato" and res["intencion"] == "compatibilidad"
    res = agente.atender(texto="es un aveo 2014")
    assert res["intencion"] == "compatibilidad" and "Sí: según el catálogo" in res["respuesta"]


def test_pide_el_vehiculo_aunque_el_clasificador_no_conozca_ninguna_palabra(agente):
    res = agente.atender(texto="¿servirá?")
    assert agente.pln.terminos_conocidos("¿servirá?") == []
    assert res["accion"] == "pedir_dato" and res["intencion"] == "compatibilidad" and res["capa"] == "deliberativa"


def test_recuerda_el_vehiculo_entre_turnos(agente):
    agente.atender(texto="tengo un jetta 2005")
    res = agente.atender(texto="busco bobina")
    assert "Volkswagen Jetta 2005" in res["respuesta"] and "BE-1126" in res["respuesta"]
    assert any("vehículo que el cliente dio antes" in t for t in res["traza"])


def test_dos_fallbacks_seguidos_ofrecen_asesor_y_escala(agente):
    agente.atender(texto="qwerty zxcvb")
    res = agente.atender(texto="asdfg hjkl")
    assert res["accion"] == "fallback" and "asesor" in res["respuesta"] and agente.pendiente == {"tipo": "escalar"}
    res = agente.atender(texto="Sí, con un asesor")
    assert res["escalar"] and res["intencion"] == "horario_contacto" and "Para el asesor:" in res["respuesta"]


def test_pedir_asesor_escala_con_resumen_de_la_cotizacion(agente):
    agente.atender(texto="cotízame 2 BG-2833")
    res = agente.atender(texto="quiero hablar con un asesor")
    assert res["escalar"] and "cotización de 1 partida(s) por $3,660.00" in res["respuesta"]


def test_mensaje_vacio(agente):
    assert agente.atender(texto="   ")["accion"] == "pedir_dato"


# --- fotos (con el doble del clasificador de piezas) ----------------------------------------------------------------
def test_foto_del_catalogo_pide_vehiculo_y_luego_busca(agente):
    res = agente.atender(imagen=b"foto:IGNITION COIL:0.95")
    assert res["accion"] == "foto_en_catalogo" and "bobina de encendido (95%)" in res["respuesta"]
    assert "¿Para qué vehículo" in res["respuesta"]
    res = agente.atender(texto="para jetta 2005")
    assert res["intencion"] == "buscar_pieza" and "BE-1126" in res["respuesta"]


def test_foto_con_vehiculo_conocido_busca_directo(agente):
    agente.atender(texto="tengo un jetta 2005")
    res = agente.atender(imagen=b"foto:IGNITION COIL:0.95")
    assert "BE-1126" in res["respuesta"]


def test_foto_de_pieza_que_no_se_vende(agente):
    res = agente.atender(imagen=b"foto:ALTERNATOR:0.99")
    assert res["accion"] == "foto_fuera_de_catalogo" and "no está en nuestro catálogo" in res["respuesta"]
    assert agente.familia_en_curso is None


def test_foto_dudosa_pide_confirmacion_y_el_si_la_resuelve(agente):
    res = agente.atender(imagen=b"foto:OXYGEN SENSOR:0.45")
    assert res["accion"] == "confirmar_foto" and "sensor de oxígeno (45%)" in res["respuesta"]
    res = agente.atender(texto="sí")
    assert res["accion"] == "foto_en_catalogo" and agente.familia_en_curso == "SO"


def test_foto_dudosa_el_cliente_elige_la_segunda(agente):
    agente.atender(imagen=b"foto:OXYGEN SENSOR:0.45")         # la segunda opción es bobina de encendido
    res = agente.atender(texto="Es bobina de encendido")
    assert res["accion"] == "foto_en_catalogo" and agente.familia_en_curso == "BE"


def test_sin_clasificador_de_fotos(servicios_texto):
    from asistente.agente import AgenteHibrido
    s = servicios_texto
    res = AgenteHibrido(s.base, s.catalogo, s.pln, None, s.umbrales).atender(imagen=b"foto:STARTER:0.9")
    assert res["accion"] == "sin_vision"


def test_reiniciar_borra_las_creencias(agente):
    agente.atender(texto="cotízame 2 BG-2833")
    agente.atender(texto="tengo un jetta 2005")
    agente.reiniciar()
    c = agente.creencias()
    assert c["vehiculo"] is None and agente.cotizacion == {} and agente.pendiente is None
