"""Agente inteligente híbrido que coordina el chatbot de PLN, el clasificador de piezas y el catálogo.

Ciclo de cada turno: percibe (texto o foto) → actualiza sus creencias (vehículo, pieza en curso, última referencia,
cotización, lo que quedó pendiente) → decide con dos capas → actúa con sus herramientas → deja la traza de su decisión.

- Capa reactiva: las reglas de la fase 1 (palabras clave, frases y entidades explícitas) y las respuestas a lo que el
  agente dejó pendiente (una confirmación, un dato que faltaba, la oferta de un asesor).
- Capa deliberativa: el clasificador de intenciones de la fase 2 con sus probabilidades. Con confianza alta actúa; si
  la intención exige un dato que falta, lo pide en lugar de fallar; con confianza media confirma (la etapa de
  confirmación del Tema 4); con confianza baja cede a las reglas y, si tampoco ellas reconocen el mensaje, responde con
  el fallback mejorado y, a la segunda vez seguida, ofrece un asesor.

Las respuestas de cada intención son las del chatbot de la fase 1 (clase Chatbot), para que las pruebas funcionales
de los avances anteriores sigan valiendo.
"""

import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass

from asistente_fase1 import Chatbot, pesos, sin_acentos


@dataclass
class Umbrales:
    # actuar, margen y exigir_objeto: elegidos con validación cruzada sobre el entrenamiento (scripts/evaluar_agente.py)
    actuar: float = 0.30       # confianza del clasificador para actuar sin preguntar
    confirmar: float = 0.30    # debajo de esto el clasificador no propone nada (umbral de la fase 2)
    margen: float = 0.20       # ventaja mínima sobre la segunda intención; si no la hay, desempatan las reglas o se confirma
    exigir_objeto: bool = True # buscar_pieza sin pieza ni vehículo reconocidos no se responde como búsqueda
    imagen: float = 0.60       # confianza de la foto para dar la pieza por identificada (umbral de la fase 2)
    fallos_para_escalar: int = 2


QUE_HACE = {
    "saludo": "saludar", "despedida": "terminar la conversación", "ayuda": "saber qué puedo hacer",
    "catalogo": "ver qué piezas manejamos", "buscar_pieza": "buscar una pieza",
    "consultar_referencia": "consultar una referencia", "precio": "saber un precio",
    "compatibilidad": "revisar si una pieza le queda a tu vehículo", "cotizar": "armar o ver tu cotización",
    "envios": "saber de los envíos", "garantia": "saber de la garantía", "formas_pago": "saber las formas de pago",
    "horario_contacto": "hablar con un asesor o saber el horario", "fuera_de_alcance": "algo que no manejo",
}
AFIRMA = {"si", "claro", "correcto", "exacto", "eso", "ok", "okey", "va", "sale", "andale", "aja", "simon", "dale",
          "afirmativo", "esa", "ese", "asi", "obvio", "porfa", "por favor", "si por favor", "si gracias", "esa misma"}
NIEGA = {"no", "nel", "negativo", "incorrecto", "tampoco", "ninguna", "ninguno", "ninguna de las dos", "no gracias"}
PIDE_HUMANO = re.compile(r"\b(asesor|asesora|humano|persona|vendedor|vendedora|alguien|agente|ejecutivo)\b")
SUGERENCIAS_INICIO = ["¿Qué piezas manejan?", "Busco bomba de gasolina para Tsuru 2005", "¿Hacen envíos?"]


def limpiar(texto):
    t = sin_acentos(unicodedata.normalize("NFC", texto.lower()))
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", t).split())


class AgenteHibrido(Chatbot):
    def __init__(self, base, catalogo, pln, vision=None, umbrales=None, politica="hibrida"):
        self.pln, self.vision = pln, vision
        self.u = umbrales or Umbrales()
        self.politica = politica                   # "hibrida" (la final), "clasificador" (fase 2) o "reglas" (fase 1)
        self.requiere = {i["nombre"]: set(i["requiere"]) for i in base["intenciones"]}
        super().__init__(base, catalogo)

    # --- creencias ---------------------------------------------------------------------------------------------
    def reiniciar(self):
        super().reiniciar()
        self.familia_en_curso = None
        self.vehiculo = None           # (clave "Marca|Modelo", año o None): el último vehículo que dio el cliente
        self.pendiente = None
        self.fallos_seguidos = 0
        self.turnos = 0

    def creencias(self):
        vehiculo = None
        if self.vehiculo:
            marca, modelo = self.vehiculo[0].split("|")
            vehiculo = f"{marca} {modelo}" + (f" {self.vehiculo[1]}" if self.vehiculo[1] else "")
        return {"vehiculo": vehiculo, "pieza_en_curso": self.nombres.get(self.familia_en_curso),
                "ultima_referencia": self.ultima_ref, "pendiente": (self.pendiente or {}).get("tipo"),
                "fallos_seguidos": self.fallos_seguidos, "turnos": self.turnos}

    def resumen_cotizacion(self):
        partidas, total = [], 0.0
        for ref, cantidad in self.cotizacion.items():
            p = self.catalogo[ref]
            importe = cantidad * p["precio"]
            total += importe
            partidas.append({"referencia": ref, "descripcion": p["descripcion"], "linea": p["linea"],
                             "cantidad": cantidad, "precio": p["precio"], "importe": importe})
        return {"partidas": partidas, "total": total}

    @staticmethod
    def presentes(ent):
        return {k for k, v in (("referencia", ent["refs"]), ("familia", ent["familia"]),
                               ("generico", ent["generico"]), ("vehiculo", ent["vehiculo"])) if v}

    # --- ciclo de un turno -------------------------------------------------------------------------------------
    def atender(self, texto=None, imagen=None):
        """Un turno del cliente: texto o los bytes de una foto. Devuelve la respuesta y la traza de la decisión."""
        inicio = time.perf_counter()
        self.turnos += 1
        if imagen is not None:
            res = self._atender_foto(imagen)
        else:
            res = self._atender_texto(texto or "")
        res.setdefault("sugerencias", [])
        res.setdefault("escalar", False)
        res["cotizacion"] = self.resumen_cotizacion()
        res["creencias"] = self.creencias()
        res["ms_agente"] = round((time.perf_counter() - inicio) * 1000, 1)
        return res

    def _salida(self, accion, intencion, respuesta, capa, confianza, traza, componentes, **extra):
        return {"accion": accion, "intencion": intencion, "respuesta": respuesta, "capa": capa,
                "confianza": None if confianza is None else round(float(confianza), 3), "traza": traza,
                "componentes": componentes, **extra}

    # --- texto -------------------------------------------------------------------------------------------------
    def _atender_texto(self, texto):
        texto = texto.strip()
        if not texto:
            return self._salida("pedir_dato", None, "Escríbeme qué pieza buscas y para qué vehículo, o mándame una foto.",
                                "reactiva", None, ["Mensaje vacío: se pide el dato."], [], sugerencias=SUGERENCIAS_INICIO)
        # 1. percepción
        corregido = self.pln.pre.corregir_texto(texto)
        ent = self.clasificador.entidades(corregido)
        probs = self.pln.probabilidades(texto)
        regla, _ = self.clasificador.identificar(corregido)
        conocidos = self.pln.terminos_conocidos(texto)
        sin_evidencia = not conocidos
        traza = [f"PLN: texto corregido «{corregido}»",
                 "Clasificador: " + ", ".join(f"{i} {p:.0%}" for i, p in probs[:3]),
                 f"Términos que el clasificador conoce: {', '.join(conocidos[:8]) or 'ninguno'}",
                 f"Reglas de la fase 1: {regla}",
                 "Entidades: " + (", ".join(f"{k}={v}" for k, v in ent.items() if v) or "ninguna")]
        componentes = ["pln", "reglas"]
        if ent["vehiculo"]:
            self.vehiculo = (ent["vehiculo"], ent["anio"])
        # 2. capa reactiva: lo que el agente dejó pendiente
        if self.pendiente:
            r = self._resolver_pendiente(texto, ent, traza, componentes)
            if r:
                return r
        # 3. política de decisión
        if self.politica == "reglas":
            return self._actuar(regla, ent, corregido, "reactiva", None, traza + ["Política de la fase 1: reglas."],
                                componentes)
        if self.politica == "clasificador":
            return self._politica_fase2(probs, ent, corregido, traza, componentes)
        return self._politica_hibrida(texto, probs, regla, ent, corregido, sin_evidencia, traza, componentes)

    def _regla_incompleta(self, corregido, ent):
        """Una intención cuyas palabras clave sí aparecen pero a la que le falta un dato requerido (p. ej., el vehículo).
        Repite el puntaje de ClasificadorReglas.identificar (fase 1) sin su filtro de requisitos."""
        cr = self.clasificador
        contenido, todas = cr.pre.raices(corregido), cr.pre.raices(corregido, quitar_vacias=False)
        presentes = self.presentes(ent)
        candidatas = []
        for nombre, r in cr.reglas.items():
            puntaje = sum(1 for x in contenido if x in r["palabras"]) + 2 * sum(1 for fr in r["frases"] if cr.contiene(todas, fr))
            if puntaje > 0 and r["requiere"] and not r["requiere"] <= presentes:
                candidatas.append((r["prioridad"], -puntaje, nombre))
        return min(candidatas)[2] if candidatas else None

    def _politica_fase2(self, probs, ent, corregido, traza, componentes):
        """La integración de la fase 2 tal cual: clasificador con umbral 0.30 y, si no, fuera de alcance."""
        viable = None
        for i, p in probs:
            if p < self.u.confirmar:
                break
            if self.requiere.get(i, set()) <= self.presentes(ent):
                viable = (i, p)
                break
        if not viable:
            return self._fallback(probs[0][1], traza + ["Fase 2: confianza baja o faltan datos."], componentes,
                                  mejorado=False)
        return self._actuar(viable[0], ent, corregido, "deliberativa", viable[1], traza, componentes)

    def _politica_hibrida(self, texto, probs, regla, ent, corregido, sin_evidencia, traza, componentes):
        (i1, p1), (i2, p2) = probs[0], probs[1]
        # 3a. reactiva: el cliente pide a una persona; se escala aunque el clasificador dude
        if PIDE_HUMANO.search(limpiar(texto)) and regla == "horario_contacto":
            return self._actuar("horario_contacto", ent, corregido, "reactiva", None,
                                traza + ["Capa reactiva: el cliente pide hablar con una persona → escalar."], componentes)
        # 3b. reactiva: el clasificador no reconoció ni una palabra; sólo las reglas pueden decir algo
        if sin_evidencia:
            if regla != "fuera_de_alcance":
                return self._actuar(regla, ent, corregido, "reactiva", None, traza + [
                    f"Capa reactiva: el clasificador no reconoció ninguna palabra; las reglas reconocen {regla}."],
                    componentes, sin_evidencia=True)
            incompleta = self._regla_incompleta(corregido, ent)
            if incompleta:
                return self._actuar_o_pedir(incompleta, None, ent, corregido, traza + [
                    f"Capa reactiva: las reglas reconocen {incompleta}, pero le falta un dato."], componentes)
            return self._fallback(p1, traza + ["Fallback: ni el clasificador ni las reglas reconocen el mensaje."],
                                  componentes)
        # 3c. deliberativa: confianza alta y sin empate con la segunda intención
        if p1 >= self.u.actuar and p1 - p2 >= self.u.margen:
            return self._actuar_o_pedir(i1, p1, ent, corregido, traza + [
                f"Capa deliberativa: {i1} {p1:.0%} (≥ {self.u.actuar:.0%}, {p1 - p2:.0%} sobre {i2})."], componentes)
        # 3d. deliberativa con duda: si las reglas eligen una de las dos más probables, desempatan; si no, se confirma
        if p1 >= self.u.confirmar:
            if regla in (i1, i2):
                return self._actuar_o_pedir(regla, p1 if regla == i1 else p2, ent, corregido, traza + [
                    f"Capa deliberativa: duda entre {i1} {p1:.0%} y {i2} {p2:.0%}; las reglas desempatan: {regla}."],
                    componentes)
            if i1 == "fuera_de_alcance":
                return self._fallback(p1, traza + [f"Fallback: el clasificador ve fuera de alcance ({p1:.0%})."],
                                      componentes)
            alternativa = i2 if i2 != "fuera_de_alcance" and p2 >= 0.10 else None
            self.pendiente = {"tipo": "confirmar_intencion", "intencion": i1, "ent": ent, "texto": corregido,
                              "alternativa": alternativa}
            opciones = ["Sí", "No"] + ([f"Quiero {QUE_HACE[alternativa]}"] if alternativa else [])
            return self._salida("confirmar", i1, f"Para no equivocarme: ¿quieres {QUE_HACE[i1]}?", "deliberativa", p1,
                                traza + [f"Capa deliberativa: duda entre {i1} {p1:.0%} y {i2} {p2:.0%}; se confirma."],
                                componentes, sugerencias=opciones)
        # 3e. confianza baja: no se adivina, salvo que las reglas reconozcan una intención a la que sólo le falta un dato
        incompleta = self._regla_incompleta(corregido, ent) if regla == "fuera_de_alcance" else None
        if incompleta:
            return self._actuar_o_pedir(incompleta, None, ent, corregido, traza + [
                f"Capa reactiva: el clasificador dudó ({p1:.0%}); las reglas reconocen {incompleta}, pero le falta un dato."],
                componentes)
        return self._fallback(p1, traza + [f"Fallback: confianza {p1:.0%} < {self.u.confirmar:.0%}."], componentes)

    def _actuar_o_pedir(self, intencion, p, ent, corregido, traza, componentes):
        """Actúa si tiene los datos que la intención exige; si falta el vehículo y lo conoce de antes, lo usa; si no, lo pide."""
        faltan = self.requiere.get(intencion, set()) - self.presentes(ent)
        if faltan == {"vehiculo"} and self.vehiculo:
            ent = {**ent, "vehiculo": self.vehiculo[0], "anio": self.vehiculo[1]}
            traza.append("Creencias: se usa el vehículo que el cliente dio antes.")
            faltan = set()
        if not faltan:
            return self._actuar(intencion, ent, corregido, "deliberativa", p, traza, componentes)
        self.pendiente = {"tipo": "dato", "intencion": intencion, "ent": ent, "texto": corregido}
        return self._salida("pedir_dato", intencion, "¿Para qué vehículo y año? Por ejemplo: «Nissan Tsuru 2005».",
                            "deliberativa", p, traza + [f"Meta: {intencion} necesita {', '.join(sorted(faltan))}; se pide."],
                            componentes, sugerencias=["Nissan Tsuru 2005", "Volkswagen Jetta 2010"])

    def _resolver_pendiente(self, texto, ent, traza, componentes):
        pend, self.pendiente = self.pendiente, None
        t = limpiar(texto)
        afirma = t in AFIRMA or t.startswith(("si ", "claro", "correcto"))
        niega = t in NIEGA or t.startswith(("no ", "ninguna"))
        if pend["tipo"] == "confirmar_intencion":
            if afirma:
                return self._actuar(pend["intencion"], pend["ent"], pend["texto"], "reactiva", None,
                                    traza + [f"Confirmación: el cliente dijo que sí a {pend['intencion']}."], componentes)
            alternativa = pend.get("alternativa")
            if alternativa and t == limpiar(f"Quiero {QUE_HACE[alternativa]}"):
                return self._actuar(alternativa, pend["ent"], pend["texto"], "reactiva", None,
                                    traza + [f"Confirmación: el cliente eligió {alternativa}."], componentes)
            if niega:
                return self._salida("pedir_dato", None, "Va. Dime con otras palabras qué necesitas: puedo buscar piezas "
                                    "por vehículo, darte precios, revisar compatibilidad, armar tu cotización o "
                                    "informarte de envíos, garantía y pagos.", "reactiva", None,
                                    traza + ["Confirmación: el cliente dijo que no."], componentes,
                                    sugerencias=SUGERENCIAS_INICIO)
        elif pend["tipo"] == "dato" and ent["vehiculo"]:
            completo = {**pend["ent"], "vehiculo": ent["vehiculo"], "anio": ent["anio"] or pend["ent"]["anio"]}
            return self._actuar(pend["intencion"], completo, pend["texto"], "deliberativa", None,
                                traza + [f"Dato recibido: vehículo para {pend['intencion']}."], componentes)
        elif pend["tipo"] == "confirmar_foto":
            elegida = None
            if afirma:
                elegida = pend["opciones"][0]
            else:
                for k in pend["opciones"]:
                    if limpiar(self.vision.clases[k]["nombre"]) in t:
                        elegida = k
            if elegida is not None:
                return self._resultado_foto(elegida, None, traza + ["Confirmación de la foto por el cliente."],
                                            ["vision", "catalogo"])
        elif pend["tipo"] == "escalar":
            if afirma:
                return self._actuar("horario_contacto", ent, texto, "reactiva", None,
                                    traza + ["El cliente aceptó hablar con un asesor."], componentes, escalar=True)
            if niega:
                self.fallos_seguidos = 0
                return self._salida("pedir_dato", None, "De acuerdo. Escríbeme la pieza y el vehículo, o mándame una "
                                    "foto de la pieza.", "reactiva", None, traza + ["El cliente no quiso asesor."],
                                    componentes, sugerencias=SUGERENCIAS_INICIO)
        traza.append(f"Lo pendiente ({pend['tipo']}) no se resolvió; el mensaje se atiende como nuevo.")
        return None

    def _fallback(self, confianza, traza, componentes, mejorado=True, pieza_desconocida=False):
        self.fallos_seguidos += 1
        respuesta = self.textos["fuera_de_alcance"].format(familias=", ".join(self.nombres.values()))
        sugerencias = []
        if pieza_desconocida:
            respuesta = ("No reconozco esa pieza en nuestro catálogo. Manejo " + ", ".join(self.nombres.values()) +
                         ". Si me la describes de otra forma o me mandas una foto, te ayudo a buscarla; también puede "
                         "revisarlo un asesor.")
            sugerencias = ["¿Qué piezas manejan?", "Hablar con un asesor"]
        elif mejorado:
            respuesta = ("No estoy seguro de haberte entendido. Manejo refacciones de motor, inyección, encendido y "
                         "dirección: puedo buscar piezas por vehículo, darte precios, revisar compatibilidad, armar tu "
                         "cotización o informarte de envíos, garantía y pagos. También puedes mandarme una foto de la pieza.")
            sugerencias = SUGERENCIAS_INICIO
            if self.fallos_seguidos >= self.u.fallos_para_escalar:
                self.pendiente = {"tipo": "escalar"}
                respuesta += "\n¿Quieres que te comunique con un asesor?"
                sugerencias = ["Sí, con un asesor", "No, sigo aquí"]
                traza.append(f"{self.fallos_seguidos} fallbacks seguidos: se ofrece un asesor.")
        return self._salida("fallback", "fuera_de_alcance", respuesta, "deliberativa", confianza, traza, componentes,
                            sugerencias=sugerencias)

    def _actuar(self, intencion, ent, texto, capa, confianza, traza, componentes, escalar=False, sin_evidencia=False):
        """Ejecuta la intención con las herramientas (catálogo, cotización) y las respuestas de la fase 1."""
        if intencion == "fuera_de_alcance":
            return self._fallback(confianza, traza, componentes, mejorado=self.politica == "hibrida")
        objeto = ent["familia"] or ent["generico"] or ent["refs"] or ent["vehiculo"]
        # si el clasificador no reconoció ni una palabra, la palabra desconocida suele ser la pieza («¿tienen balatas?»):
        # no se supone que hable de la pieza en curso
        if (self.politica == "hibrida" and self.u.exigir_objeto and intencion == "buscar_pieza" and not objeto
                and (sin_evidencia or not self.familia_en_curso)):
            return self._fallback(confianza, traza + ["Meta: buscar una pieza exige reconocer la pieza o el vehículo; "
                                                      "no se reconoce ninguno → no se adivina."], componentes,
                                  pieza_desconocida=True)
        # una pieza que no está en el catálogo («busco balatas para tsuru», «¿cuánto cuestan los amortiguadores?»): el
        # mensaje pide una pieza, no nombra ninguna del catálogo, no hay una pieza de antes y trae una palabra desconocida
        if (self.politica == "hibrida" and self.u.exigir_objeto and intencion in ("buscar_pieza", "precio", "compatibilidad")
                and not (ent["familia"] or ent["generico"] or ent["refs"]) and not self.familia_en_curso
                and not (intencion != "buscar_pieza" and self.ultima_ref)):
            desconocidas = self.pln.terminos_desconocidos(texto)
            if desconocidas:
                return self._fallback(confianza, traza + [
                    f"Meta: {intencion} pide una pieza; «{desconocidas[0]}» no es del catálogo ni del vocabulario y no hay "
                    "una pieza de antes → se dice que no se reconoce."], componentes, pieza_desconocida=True)
        self.fallos_seguidos = 0
        ent = dict(ent)
        if ent["familia"]:
            self.familia_en_curso = ent["familia"]
        elif not ent["generico"] and not ent["refs"] and self.familia_en_curso:
            if intencion == "buscar_pieza" or (intencion in ("precio", "compatibilidad") and not self.ultima_ref):
                ent["familia"] = self.familia_en_curso
                traza.append(f"Creencias: pieza en curso {self.nombres[self.familia_en_curso]} (de la foto o de antes).")
        if intencion in ("buscar_pieza", "precio") and ent["familia"] and not ent["vehiculo"] and self.vehiculo \
                and self.politica == "hibrida" and not ent["refs"]:
            ent["vehiculo"], ent["anio"] = self.vehiculo
            traza.append("Creencias: se filtra por el vehículo que el cliente dio antes.")
        if intencion in ("buscar_pieza", "precio", "compatibilidad", "consultar_referencia", "cotizar", "catalogo"):
            componentes = componentes + ["catalogo"]
        respuesta = self.responder_intencion(intencion, ent, texto)
        escalar = escalar or (intencion == "horario_contacto" and bool(PIDE_HUMANO.search(limpiar(texto))))
        sugerencias = self._sugerencias(intencion, ent)
        if escalar:
            respuesta += "\n" + self.resumen_para_asesor()
        return self._salida("responder", intencion, respuesta, capa, confianza, traza, componentes,
                            escalar=bool(escalar), sugerencias=sugerencias)

    def responder_intencion(self, intencion, ent, texto):
        if intencion == "cotizar":
            return self.r_cotizar(ent, texto)
        if hasattr(self, "r_" + intencion):
            return getattr(self, "r_" + intencion)(ent)
        if intencion == "catalogo":
            conteo = Counter(p["familia"] for p in self.catalogo.values())
            return "Manejo refacciones de motor, inyección, encendido y dirección: " + \
                ", ".join(f"{self.nombres[c]} ({n})" for c, n in conteo.items()) + "."
        return self.textos[intencion].format(familias=", ".join(self.nombres.values()))

    def resumen_para_asesor(self):
        partes = []
        if self.vehiculo:
            partes.append("vehículo " + self.creencias()["vehiculo"])
        if self.familia_en_curso:
            partes.append("busca " + self.nombres[self.familia_en_curso])
        c = self.resumen_cotizacion()
        if c["partidas"]:
            partes.append(f"cotización de {len(c['partidas'])} partida(s) por {pesos(c['total'])}")
        return "Para el asesor: " + ("; ".join(partes) if partes else "cliente sin cotización todavía") + "."

    def _sugerencias(self, intencion, ent):
        if intencion == "buscar_pieza" and not ent["vehiculo"]:
            return ["Para Nissan Tsuru 2005", "Para Volkswagen Jetta 2010"]
        if intencion in ("buscar_pieza", "consultar_referencia", "precio", "compatibilidad") and self.ultima_ref:
            return [f"Cotízame 1 {self.ultima_ref}", "¿Hacen envíos?", "Hablar con un asesor"]
        if intencion == "cotizar" and self.cotizacion:
            return ["¿Qué formas de pago aceptan?", "Hablar con un asesor", "Borra mi cotización"]
        if intencion in ("saludo", "ayuda", "catalogo"):
            return SUGERENCIAS_INICIO
        return []

    # --- foto ---------------------------------------------------------------------------------------------------
    def _atender_foto(self, datos):
        if self.vision is None:
            return self._salida("sin_vision", None, "Por ahora no puedo revisar fotos. Escríbeme el nombre de la pieza y "
                                "tu vehículo, por ejemplo «bobina para Jetta 2005».", "reactiva", None,
                                ["El clasificador de piezas no está disponible."], [])
        probs = self.vision.clasificar(datos)          # lanza ErrorImagen si la foto no sirve
        (a, pa), (b, pb) = probs[0], probs[1]
        nombres = self.vision.clases
        traza = ["Visión: " + ", ".join(f"{nombres[k]['nombre']} {p:.0%}" for k, p in probs[:3])]
        if pa < self.u.imagen:
            self.pendiente = {"tipo": "confirmar_foto", "opciones": [a, b]}
            return self._salida("confirmar_foto", None,
                                f"No estoy seguro de qué pieza es: podría ser {nombres[a]['nombre']} ({pa:.0%}) o "
                                f"{nombres[b]['nombre']} ({pb:.0%}). ¿Me dices cuál es, o me mandas otra foto con mejor luz?",
                                "deliberativa", pa, traza + [f"Confianza {pa:.0%} < {self.u.imagen:.0%}: se confirma."],
                                ["vision"], sugerencias=[f"Es {nombres[a]['nombre']}", f"Es {nombres[b]['nombre']}",
                                                         "Ninguna de las dos"], pieza=nombres[a])
        return self._resultado_foto(a, pa, traza, ["vision", "catalogo"])

    def _resultado_foto(self, k, confianza, traza, componentes):
        clase = self.vision.clases[k]
        nombre, familia = clase["nombre"], clase["familia"]
        conf = f" ({confianza:.0%})" if confianza is not None else ""
        if not familia:
            self.familia_en_curso = None
            return self._salida("foto_fuera_de_catalogo", "fuera_de_alcance",
                                f"En la foto veo {nombre}{conf}. Esa pieza no está en nuestro catálogo; manejo "
                                f"{', '.join(self.nombres.values())}. Si quieres, un asesor puede ayudarte.",
                                "deliberativa", confianza, traza + ["La clase no corresponde a ninguna familia del catálogo."],
                                componentes, sugerencias=["Hablar con un asesor", "¿Qué piezas manejan?"], pieza=clase)
        self.familia_en_curso = familia
        if self.vehiculo:          # meta: si ya conoce el vehículo, busca de una vez
            ent = {"refs": [], "familia": familia, "generico": None, "vehiculo": self.vehiculo[0],
                   "anio": self.vehiculo[1], "cantidad": None}
            respuesta = f"En la foto veo {nombre}{conf}. " + self.r_buscar_pieza(ent)
            return self._salida("foto_en_catalogo", "buscar_pieza", respuesta, "deliberativa", confianza,
                                traza + ["Creencias: ya conocía el vehículo; se busca directo en el catálogo."], componentes,
                                sugerencias=self._sugerencias("buscar_pieza", ent), pieza=clase)
        n = sum(1 for p in self.catalogo.values() if p["familia"] == familia)
        self.pendiente = {"tipo": "dato", "intencion": "buscar_pieza", "texto": "",
                          "ent": {"refs": [], "familia": familia, "generico": None, "vehiculo": None, "anio": None,
                                  "cantidad": None}}
        return self._salida("foto_en_catalogo", "buscar_pieza",
                            f"En la foto veo {nombre}{conf}. Manejo {n} referencias de {self.nombres[familia]}. "
                            "¿Para qué vehículo y año la necesitas?", "deliberativa", confianza,
                            traza + ["Meta: falta el vehículo para buscar; se pide."], componentes,
                            sugerencias=["Para Nissan Tsuru 2005", "Para Volkswagen Jetta 2010"], pieza=clase)
