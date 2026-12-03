"""Interfaz web del asistente de refacciones GRTR (Streamlit).

La interfaz no llama a los modelos directamente: todo pasa por la API REST de Flask (asistente/api.py). Si no se le da
API_URL (variable de entorno o secreto de Streamlit), levanta la API dentro del mismo proceso, en 127.0.0.1, y la consume
por HTTP; así una sola URL pública de Streamlit Community Cloud sirve la aplicación completa.
"""

import json
import os
import uuid

import requests
import streamlit as st

RAIZ = os.path.dirname(os.path.abspath(__file__))
FOTOS_DEMO = os.environ.get("FOTOS_DEMO", os.path.join(RAIZ, "datos", "fotos_demo"))
REPO = "https://github.com/AutomIA-TR/asistente-refacciones-grtr"
NOMBRE_CAPA = {"reactiva": "capa reactiva (reglas)", "deliberativa": "capa deliberativa (clasificador y metas)"}
NOMBRE_ACCION = {"responder": "respondió", "confirmar": "pidió confirmación", "pedir_dato": "pidió un dato",
                 "fallback": "no adivinó (fallback)", "foto_en_catalogo": "identificó la pieza",
                 "foto_fuera_de_catalogo": "identificó una pieza que no se vende", "confirmar_foto": "dudó de la foto",
                 "sin_vision": "fotos no disponibles"}

st.set_page_config(page_title="Asistente de refacciones GRTR", page_icon="🔧", layout="wide")


# --- conexión con la API --------------------------------------------------------------------------------------------
def url_configurada():
    try:
        if "API_URL" in st.secrets:
            return st.secrets["API_URL"]
    except Exception:              # sin archivo de secretos
        pass
    return os.environ.get("API_URL")


@st.cache_resource(show_spinner="Cargando los modelos del asistente (sólo la primera vez)…")
def api_embebida():
    from asistente.servidor import iniciar_en_hilo
    url, _ = iniciar_en_hilo()
    return url


def url_api():
    return (url_configurada() or api_embebida()).rstrip("/")


def llamar(metodo, ruta, timeout=15, **kw):
    """Llama a la API. Devuelve (datos, None) o (None, mensaje de error para el usuario)."""
    for intento in (1, 2):
        try:
            r = requests.request(metodo, url_api() + ruta, timeout=timeout, **kw)
        except requests.Timeout:
            return None, "El servicio del asistente tardó demasiado en contestar. Intenta de nuevo."
        except requests.ConnectionError:
            if intento == 1:
                continue
            return None, "No pude comunicarme con el servicio del asistente. Intenta de nuevo en unos segundos."
        try:
            datos = r.json()
        except ValueError:
            return None, f"El servicio contestó algo inesperado (código {r.status_code})."
        if r.status_code >= 400:
            err = datos.get("error", {})
            extra = f" (referencia {err['id_solicitud']})" if r.status_code >= 500 and err.get("id_solicitud") else ""
            return None, err.get("mensaje", f"Error {r.status_code}") + extra
        return datos, None
    return None, "No pude comunicarme con el servicio del asistente."


@st.cache_data(show_spinner=False)
def _fotos_demo():
    from asistente.servidor import asegurar_fotos_demo
    carpeta = asegurar_fotos_demo(FOTOS_DEMO)
    with open(os.path.join(carpeta, "fotos_demo.json"), encoding="utf-8") as f:
        demos = json.load(f)
    for d in demos:
        with open(os.path.join(carpeta, d["archivo"]), "rb") as f:
            d["datos"] = f.read()
    return demos


def fotos_demo():
    """Fotos de prueba (Kaggle, Apache 2.0). Si no están en datos/fotos_demo, se bajan de la versión publicada del modelo.
    Si falla, no se guarda en caché: se reintenta en la siguiente interacción."""
    try:
        return _fotos_demo()
    except Exception:
        return []


# --- estado de la conversación --------------------------------------------------------------------------------------
def nueva_conversacion():
    if "sesion" in st.session_state:
        llamar("POST", "/api/v1/sesion/reiniciar", json={"sesion": st.session_state.sesion})
    st.session_state.sesion = uuid.uuid4().hex
    st.session_state.historial = [{"rol": "assistant", "texto": "¡Hola! Soy el asistente de refacciones de GRTR. "
                                   "Escríbeme qué pieza buscas y para qué vehículo, o mándame una foto de la pieza.",
                                   "res": None}]
    st.session_state.ultimo = None
    st.session_state.foto_n = 0


if "sesion" not in st.session_state:
    nueva_conversacion()


def enviar_texto(texto):
    st.session_state.historial.append({"rol": "user", "texto": texto})
    datos, error = llamar("POST", "/api/v1/mensaje", json={"sesion": st.session_state.sesion, "texto": texto})
    registrar(datos, error)


def enviar_foto(nombre, contenido, tipo):
    st.session_state.historial.append({"rol": "user", "texto": f"[foto: {nombre}]", "foto": contenido})
    datos, error = llamar("POST", "/api/v1/imagen", timeout=30, data={"sesion": st.session_state.sesion},
                          files={"foto": (nombre, contenido, tipo or "application/octet-stream")})
    registrar(datos, error)


def registrar(datos, error):
    if error:
        st.session_state.historial.append({"rol": "assistant", "texto": "⚠️ " + error, "res": None, "error": True})
        return
    st.session_state.historial.append({"rol": "assistant", "texto": datos["respuesta"], "res": datos})
    st.session_state.ultimo = datos


def pesos(x):
    return f"${x:,.2f}"


# --- encabezado -----------------------------------------------------------------------------------------------------
st.title("🔧 Asistente de refacciones GRTR")
st.caption("Prototipo académico · Maestría en IA, Universidad Tecmilenio · Jaime Eduardo Silva Navarro. "
           "El catálogo y los precios son **sintéticos**, y las políticas de envío, garantía y pago son de ejemplo.")
salud, error_salud = llamar("GET", "/api/v1/salud", timeout=60)
if error_salud:
    st.error("El servicio del asistente no está disponible: " + error_salud)
elif not salud["componentes"]["vision"]["disponible"]:
    st.warning("Las fotos no están disponibles por ahora; el asistente sí atiende por texto.")

pestana_chat, pestana_monitoreo, pestana_acerca = st.tabs(["💬 Asistente", "📈 Monitoreo", "ℹ️ Acerca de"])

# --- pestaña del asistente ------------------------------------------------------------------------------------------
with pestana_chat:
    col_chat, col_panel = st.columns([0.64, 0.36], gap="large")
    with col_panel:
        st.subheader("📷 Foto de la pieza")
        st.caption("Identifico 10 tipos de pieza; 5 están en el catálogo. La foto no se guarda.")
        modo = st.radio("Fuente", ["Subir archivo", "Foto de ejemplo", "Cámara"], horizontal=True,
                        label_visibility="collapsed")
        n = st.session_state.foto_n
        if modo == "Subir archivo":
            archivo = st.file_uploader("Foto (JPG, PNG o WEBP, hasta 8 MB)", type=["jpg", "jpeg", "png", "webp"],
                                       key=f"subida_{n}")
            if archivo and st.button("Enviar foto", type="primary", key=f"enviar_subida_{n}"):
                enviar_foto(archivo.name, archivo.getvalue(), archivo.type)
                st.session_state.foto_n += 1
                st.rerun()
        elif modo == "Foto de ejemplo":
            demos = fotos_demo()
            if not demos:
                st.info("No hay fotos de ejemplo en este despliegue.")
            else:
                etiquetas = {d["nombre"] + (" (foto difícil)" if d.get("nota") else ""): d for d in demos}
                elegida = etiquetas[st.selectbox("Pieza", list(etiquetas), key=f"demo_{n}")]
                st.image(elegida["datos"], width=160, caption="Foto pública de Kaggle (Apache 2.0)")
                if st.button("Enviar esta foto", type="primary", key=f"enviar_demo_{n}"):
                    enviar_foto(elegida["archivo"], elegida["datos"], "image/jpeg")
                    st.session_state.foto_n += 1
                    st.rerun()
        else:
            camara = st.camera_input("Toma la foto", key=f"camara_{n}")
            if camara and st.button("Enviar foto", type="primary", key=f"enviar_camara_{n}"):
                enviar_foto("camara.jpg", camara.getvalue(), camara.type)
                st.session_state.foto_n += 1
                st.rerun()

        st.divider()
        st.subheader("🧾 Tu cotización")
        ultimo = st.session_state.ultimo
        cot = (ultimo or {}).get("cotizacion") or {"partidas": [], "total": 0}
        if cot["partidas"]:
            st.dataframe([{"Ref.": p["referencia"], "Cant.": p["cantidad"], "Precio": pesos(p["precio"]),
                           "Importe": pesos(p["importe"])} for p in cot["partidas"]], hide_index=True, width="stretch")
            for p in cot["partidas"]:
                st.caption(f"{p['referencia']}: {p['descripcion'].title()} · {p['linea']}")
            st.markdown(f"**Total estimado: {pesos(cot['total'])}**")
            st.caption("Precios de lista sintéticos. IVA, existencia y envío los confirma un asesor.")
        else:
            st.caption("Vacía. Prueba «cotízame 2 BG-2833».")
        if st.button("🙋 Hablar con un asesor", width="stretch"):
            enviar_texto("quiero hablar con un asesor")
            st.rerun()

        creencias = (ultimo or {}).get("creencias") or {}
        sabe = {k: v for k, v in (("Vehículo", creencias.get("vehiculo")), ("Pieza", creencias.get("pieza_en_curso")),
                                  ("Última referencia", creencias.get("ultima_referencia"))) if v}
        if sabe:
            st.divider()
            st.subheader("🧠 Lo que el asistente sabe")
            for k, v in sabe.items():
                st.markdown(f"- **{k}:** {v}")
        st.divider()
        if st.button("🔄 Nueva conversación", width="stretch"):
            nueva_conversacion()
            st.rerun()

    with col_chat:
        for k, m in enumerate(st.session_state.historial):
            with st.chat_message(m["rol"], avatar="🔧" if m["rol"] == "assistant" else "🧑"):
                if m.get("foto"):
                    st.image(m["foto"], width=180)
                else:
                    st.markdown(m["texto"].replace("\n", "  \n"))
                res = m.get("res")
                if res:
                    partes = [NOMBRE_ACCION.get(res["accion"], res["accion"])]
                    if res.get("intencion"):
                        partes.append(f"intención **{res['intencion']}**")
                    if res.get("confianza") is not None:
                        partes.append(f"confianza {res['confianza']:.0%}")
                    partes.append(NOMBRE_CAPA.get(res["capa"], res["capa"]))
                    st.caption(" · ".join(partes) + (" · 🙋 escalado a un asesor" if res.get("escalar") else ""))
                    with st.expander("¿Cómo lo decidió?"):
                        st.markdown("\n".join(f"{j + 1}. {t}" for j, t in enumerate(res["traza"])))
                        st.caption(f"Componentes: {', '.join(res['componentes']) or '—'} · "
                                   f"agente {res['ms_agente']} ms · solicitud {res['id_solicitud']}")
        sugerencias = (st.session_state.ultimo or {}).get("sugerencias") or []
        if st.session_state.historial[-1]["rol"] == "assistant" and len(st.session_state.historial) == 1:
            sugerencias = ["¿Qué piezas manejan?", "Busco bomba de gasolina para Tsuru 2005", "¿Hacen envíos?"]
        if sugerencias:
            columnas = st.columns(len(sugerencias))
            for col, s in zip(columnas, sugerencias):
                if col.button(s, key=f"sug_{len(st.session_state.historial)}_{s}", width="stretch"):
                    enviar_texto(s)
                    st.rerun()

    if texto := st.chat_input("Escribe tu mensaje… (por ejemplo: «¿le queda a un Aveo 2014?»)"):
        enviar_texto(texto)
        st.rerun()

# --- pestaña de monitoreo -------------------------------------------------------------------------------------------
with pestana_monitoreo:
    st.subheader("Monitoreo del servicio")
    st.caption("Métricas en memoria desde el último arranque de la API (`/api/v1/metricas`). No incluyen textos ni fotos.")
    st.button("Actualizar", key="actualizar_metricas")
    met, error_met = llamar("GET", "/api/v1/metricas")
    if error_met:
        st.error(error_met)
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Turnos atendidos", met["turnos"])
        c2.metric("Tasa de fallback", f"{met['tasa_fallback']:.1%}")
        c3.metric("Tasa de confirmación", f"{met['tasa_confirmacion']:.1%}")
        c4.metric("Tasa de escalamiento", f"{met['tasa_escalamiento']:.1%}")
        st.markdown("**Latencia por ruta (ms)**")
        st.dataframe([{"Ruta": r, "Solicitudes": v["n"], "p50": v["p50"], "p95": v["p95"], "Máx.": v["max"]}
                      for r, v in met["latencia_ms"].items()], hide_index=True, width="stretch")
        c5, c6 = st.columns(2)
        c5.markdown("**Decisiones del agente**")
        c5.json({"acciones": met["acciones"], "capas": met["capas"]})
        c6.markdown("**Códigos de respuesta y errores**")
        c6.json({"códigos": met["codigos"], "errores": met["errores"]})
    if salud:
        with st.expander("Estado de los componentes (`/api/v1/salud`)"):
            st.json(salud)

# --- pestaña acerca de ----------------------------------------------------------------------------------------------
with pestana_acerca:
    st.subheader("Cómo funciona")
    st.markdown(f"""
- **Interfaz (Streamlit)** → **API REST (Flask)** → **agente híbrido**, que coordina tres herramientas:
  el **chatbot de PLN** (preprocesamiento con NLTK y clasificador de intenciones bolsa de palabras + SVM lineal),
  el **clasificador de piezas** (ResNet50 con transferencia de aprendizaje, servido con ONNX Runtime) y el **catálogo**.
- El agente tiene una **capa reactiva** (las reglas de la fase 1) y una **capa deliberativa** (las probabilidades del
  clasificador, lo que ya sabe de la conversación y la meta de cotizar): actúa si está seguro, pide el dato que falta,
  confirma cuando duda y ofrece un asesor si no entiende dos veces seguidas.
- **Privacidad:** las fotos y los textos no se guardan; la bitácora registra sólo tiempos y decisiones.
- **Limitaciones:** catálogo sintético de 248 productos; el clasificador de fotos reconoce 10 tipos de pieza con fotos de
  estudio, no de piezas sucias o desarmadas; el asistente no confirma existencias ni precios reales.

Código fuente: [{REPO}]({REPO})
""")
