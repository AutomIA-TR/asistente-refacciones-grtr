# Asistente de refacciones GRTR

Aplicación web inteligente para los clientes de una distribuidora de refacciones automotrices: busca piezas por tipo y
vehículo, da precios, revisa compatibilidad, arma una cotización preliminar, **identifica la pieza en una foto** y responde
dudas de envío, garantía, pagos y contacto. Un **agente híbrido** coordina el chatbot de lenguaje natural, el clasificador
de imágenes y el catálogo.

Proyecto final de la Maestría en Inteligencia Artificial (Universidad Tecmilenio), curso *Desarrollo de aplicaciones con
inteligencia artificial*. Autor: Jaime Eduardo Silva Navarro.

- **Aplicación pública:** https://asistente-refacciones-grtr.streamlit.app
- **Modelo de piezas:** versión [`modelo-v1`](https://github.com/AutomIA-TR/asistente-refacciones-grtr/releases/tag/modelo-v1) (ONNX y fotos de ejemplo, con su md5 en `modelos/piezas_resnet50.json`)
- **API publicada con Cloudflare Tunnel:** `colab_api_cloudflare.ipynb` (URL temporal de `trycloudflare.com`)

## Arquitectura

```
Navegador ──► Streamlit (streamlit_app.py) ──HTTP/JSON──► API REST Flask (asistente/api.py, waitress)
                                                              │
                                                              ▼
                                               Agente híbrido (asistente/agente.py)
                                  ┌────────────────────┬──────┴─────────────┬─────────────────────┐
                                  ▼                    ▼                    ▼                     ▼
                         Capa reactiva:        Capa deliberativa:    Clasificador de       Catálogo y
                         reglas de la fase 1   clasificador de       piezas: ResNet50      cotización
                         y lo pendiente        intenciones (NLTK +   (ONNX Runtime)        (fase 1)
                                               BoW + SVM) y metas
```

En Streamlit Community Cloud la API corre en el mismo despliegue, en `127.0.0.1`, y la interfaz la consume por HTTP como
a cualquier otra API; con la variable `API_URL` la interfaz usa una API externa.

**Cómo decide el agente cada mensaje de texto:**
1. *Lo pendiente:* si quedó algo pendiente (una confirmación, el vehículo que pidió, la oferta de un asesor), lo resuelve.
   *Reactivo:* si el cliente pide a una persona, escala.
2. *Reactivo:* si el clasificador no reconoce ni una palabra del mensaje, deciden las reglas de la fase 1.
3. *Deliberativo:* con confianza ≥ 30 % y 20 puntos de ventaja sobre la segunda intención, actúa (y si a la intención le
   falta el vehículo, lo toma de lo que el cliente dijo antes o lo pide).
4. *Deliberativo con duda:* si las reglas eligen una de las dos intenciones más probables, desempatan; si no, confirma.
5. Con confianza baja no adivina: responde qué sí puede hacer y, a la segunda vez seguida, ofrece un asesor.

Antes de actuar revisa dos metas: buscar una pieza exige reconocer la pieza o el vehículo, y si el mensaje pide una pieza
que no nombra ninguna del catálogo, sin una pieza de antes y con una palabra que el clasificador nunca vio («busco balatas
para tsuru 2005»), dice que no la reconoce y ofrece un asesor.

Los umbrales se eligieron con validación cruzada sobre las frases de entrenamiento (`scripts/evaluar_agente.py`).

## Resultados

| Política de decisión | 105 frases de prueba (exactitud · errores) | 23 frases de límite | 43 turnos del Avance 1 |
|---|---|---|---|
| Reglas (fase 1) | 0.771 · 14 | 16 | 43 |
| Clasificador con umbral (fase 2) | 0.829 · 6 | 19 | 41 |
| **Agente híbrido (final)** | **0.829 · 6** | **20** + 1 confirmación, sin errores | **43** |

Detalle en `resultados/evaluacion_agente.json`. Las métricas del clasificador de piezas están en
`modelos/piezas_resnet50.json` y las de carga en `resultados/prueba_carga.json`.

## Estructura

| Ruta | Qué es |
|---|---|
| `streamlit_app.py` | Interfaz web: chat, foto (archivo, cámara o ejemplo), cotización, traza de cada decisión y monitoreo |
| `asistente/api.py` | API REST Flask: `/mensaje`, `/imagen`, `/intencion`, `/pieza`, `/sesion/reiniciar`, `/salud`, `/metricas` |
| `asistente/agente.py` | Agente híbrido (capa reactiva + capa deliberativa) |
| `asistente/pln.py` | Preprocesamiento y clasificador de intenciones de la fase 2 (copia literal de su notebook) |
| `asistente/vision.py` | Clasificador de piezas con ONNX Runtime y el preprocesamiento de ResNet50 sin TensorFlow |
| `asistente/monitoreo.py` | Bitácora JSON (sin textos ni fotos) y métricas en memoria |
| `asistente/servidor.py` | Carga de los componentes y arranque de la API con waitress (en hilo o sola) |
| `asistente_fase1.py` | El chatbot de reglas de la fase 1, sin cambios |
| `colab_exportar_modelo.ipynb` | Entrena ResNet50 como la fase 2 y exporta el modelo |
| `colab_api_cloudflare.ipynb` | Publica la API con Cloudflare Tunnel y la prueba desde la URL pública |
| `scripts/convertir_modelo.py` | Convierte el modelo a ONNX y comprueba que la app da lo mismo que Keras en las 290 fotos de prueba |
| `scripts/evaluar_agente.py` | Elige los umbrales del agente y compara las tres políticas |
| `scripts/prueba_carga.py` | Latencia, concurrencia y memoria de la API |
| `pruebas/` | 88 pruebas (pytest) y `versiones_rotas.py`, el banco de versiones rotas |
| `modelos/piezas_resnet50.json` | Clases, métricas, md5 y dirección del modelo publicado |
| `datos/` | Base de conocimiento, catálogo sintético, frases de entrenamiento y fotos de ejemplo |
| `asistente_refacciones.ipynb`, `asistente_fase2.ipynb` | Los notebooks de las fases 1 y 2, con sus salidas |

## Cómo correrlo

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py            # interfaz + API en el mismo proceso
python -m asistente.servidor --puerto 5000 # sólo la API
```

El modelo de piezas (94 MB) no va en el repositorio: la API lo baja la primera vez de la versión publicada en GitHub
(`modelos/piezas_resnet50.json`, campo `url`) y comprueba su md5. Sin él, la aplicación atiende por texto y lo avisa.

**Pruebas:** `pip install -r requirements-dev.txt`, luego `python -m pytest pruebas` y `python pruebas/versiones_rotas.py`
(termina en `Todo bien.` si las pruebas cazan las 22 versiones rotas).

## API

```bash
curl -s $URL/api/v1/salud
curl -s -X POST $URL/api/v1/mensaje -H "Content-Type: application/json" \
     -d '{"sesion": "mi-sesion-001", "texto": "busco bomba de gasolina para tsuru 2005"}'
curl -s -X POST $URL/api/v1/imagen -F sesion=mi-sesion-001 -F foto=@pieza.jpg
```

Cada respuesta del agente trae `respuesta`, `accion`, `intencion`, `confianza`, `capa`, `traza`, `componentes`,
`sugerencias`, `escalar`, `cotizacion` y `creencias`. Los errores son JSON con código 400, 404, 405, 413, 415, 500 o 503
y un mensaje en español.

## Sobre los datos

**El catálogo es sintético.** Referencias, aplicaciones y precios son fabricados; conserva sólo la estructura de familias
del catálogo real y niveles de precio aproximados, y ninguna referencia coincide con una real. Los textos de envíos,
garantía, formas de pago y horario son de ejemplo. Las frases de entrenamiento también son sintéticas. Las fotos son del
conjunto público «50 Types of Car Parts» de Kaggle (`gpiosenka/car-parts-40-classes`, licencia Apache 2.0).
La aplicación no guarda las fotos ni los textos de los clientes.
