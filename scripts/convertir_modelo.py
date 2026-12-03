"""Convierte el modelo de piezas exportado de Colab (.keras) a ONNX y comprueba que la app da lo mismo que Keras.

Entrada: modelo_piezas_final.zip, el que descarga la sección 13 de colab_exportar_modelo.ipynb.
Salida:  modelos/piezas_resnet50.onnx y modelos/piezas_resnet50.json (clases, métricas y la verificación).

La verificación pasa las 290 fotos de prueba por el camino de la app (asistente/vision.py: PIL, redimensionado bilineal
en NumPy y ONNX Runtime) y compara contra las probabilidades que dio Keras en Colab sobre las mismas fotos. Se niega a
escribir si alguna foto cambia de clase o si la exactitud no es la de Colab.

Requiere TensorFlow y Keras (las versiones de Colab) además de onnxruntime. Uso, desde la raíz del repositorio:
    python scripts/convertir_modelo.py <modelo_piezas_final.zip> [--fotos-demo datos/fotos_demo]
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asistente.vision import ClasificadorPiezas  # noqa: E402

# Diferencia máxima de probabilidad aceptada entre Keras en Colab y la app. No viene de ONNX (difiere de Keras en ~1e-6)
# sino de decodificar el JPEG con Pillow en lugar de TensorFlow: en la prueba en seco, con fotos de ruido (el peor caso
# para un decodificador) los píxeles diferían hasta en 5 niveles y las probabilidades hasta en 9.3e-3. Además de esta
# tolerancia, ninguna foto puede cambiar de clase y la exactitud tiene que ser idéntica.
TOLERANCIA = 0.02


def md5(ruta):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--salida", default="modelos")
    ap.add_argument("--fotos-demo", default=None,
                    help="carpeta donde dejar una foto de prueba bien clasificada por clase y la más dudosa (y su zip)")
    ap.add_argument("--version", default="https://github.com/AutomIA-TR/asistente-refacciones-grtr/releases/download/"
                                         "modelo-v1/", help="dirección de la versión publicada con el .onnx y las fotos")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp()
    with zipfile.ZipFile(args.zip) as z:
        z.extractall(tmp)
    with open(os.path.join(tmp, "metadatos_modelo.json"), encoding="utf-8") as f:
        meta = json.load(f)
    ruta_keras = os.path.join(tmp, "piezas_resnet50.keras")
    assert md5(ruta_keras) == meta["md5_keras"], "El .keras no coincide con el md5 de sus metadatos"
    fotos_dir = os.path.join(tmp, "fotos")
    with zipfile.ZipFile(os.path.join(tmp, "fotos_prueba.zip")) as z:
        z.extractall(fotos_dir)
    prob_keras = np.load(os.path.join(tmp, "prob_prueba_keras.npy"))
    print(f"Modelo de Colab: TF {meta['tensorflow']} · Keras {meta['keras']} · etapa {meta['etapa_final']} · "
          f"exactitud en prueba {meta['exactitud_prueba']:.4f} · {len(meta['fotos_prueba'])} fotos")

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras
    import tensorflow as tf
    print(f"Aquí: TF {tf.__version__} · Keras {keras.__version__}")
    modelo = keras.models.load_model(ruta_keras)
    modelo.predict(np.zeros((1, meta["tamano"], meta["tamano"], 3), dtype="float32"), verbose=0)   # export exige una llamada
    os.makedirs(args.salida, exist_ok=True)
    ruta_onnx = os.path.join(args.salida, "piezas_resnet50.onnx")
    modelo.export(ruta_onnx, format="onnx")

    clases = [{"clase": c["clase"], "nombre": c["nombre"], "familia": c["familia"]} for c in meta["clases"]]
    ruta_meta = os.path.join(args.salida, "piezas_resnet50.json")
    salida_meta = {"tamano": meta["tamano"], "clases": clases, "preprocesamiento": meta["preprocesamiento"],
                   "url": args.version + "piezas_resnet50.onnx"}
    with open(ruta_meta, "w", encoding="utf-8") as f:
        json.dump(salida_meta, f, ensure_ascii=False, indent=1)

    # verificación: el camino completo de la app contra Keras en Colab
    vision = ClasificadorPiezas(ruta_onnx, ruta_meta)
    indice = {c["clase"]: k for k, c in enumerate(clases)}
    y = np.array([indice[f["clase"]] for f in meta["fotos_prueba"]])
    prob_app = np.zeros_like(prob_keras)
    for k, f in enumerate(meta["fotos_prueba"]):
        with open(os.path.join(fotos_dir, f["archivo"]), "rb") as fh:
            datos = fh.read()
        assert hashlib.md5(datos).hexdigest() == f["md5"], f"La foto {f['archivo']} no es la de Colab"
        prob_app[k] = vision.probabilidades_lote(vision.preparar(vision.abrir(datos)))[0]
    dif = float(np.abs(prob_app - prob_keras).max())
    dif_media = float(np.abs(prob_app - prob_keras).max(1).mean())
    cambian = int((prob_app.argmax(1) != prob_keras.argmax(1)).sum())
    exactitud_app = float((prob_app.argmax(1) == y).mean())
    exactitud_keras = float((prob_keras.argmax(1) == y).mean())
    print(f"Verificación en {len(y)} fotos de prueba · diferencia máxima de probabilidad: {dif:.2e} · "
          f"(media por foto {dif_media:.2e}) · fotos que cambian de clase: {cambian}")
    print(f"Exactitud · Keras en Colab: {exactitud_keras:.4f} · app (PIL + NumPy + ONNX Runtime): {exactitud_app:.4f}")

    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    p, r, f1, _ = precision_recall_fscore_support(y, prob_app.argmax(1), average="macro", zero_division=0)
    salida_meta.update({
        "md5_onnx": md5(ruta_onnx), "md5_keras": meta["md5_keras"], "colab": {k: meta[k] for k in (
            "creado_utc", "python", "tensorflow", "keras", "gpu", "etapa_final", "particiones", "exactitud_a",
            "exactitud_b", "val_a", "val_b")},
        "prueba": {"fotos": len(y), "exactitud": exactitud_app, "precision_macro": float(p), "recall_macro": float(r),
                   "f1_macro": float(f1), "matriz_confusion": confusion_matrix(y, prob_app.argmax(1)).tolist()},
        "verificacion": {"diferencia_maxima": dif, "diferencia_media": dif_media, "fotos_que_cambian": cambian, "exactitud_keras_colab": exactitud_keras,
                         "tolerancia": TOLERANCIA},
    })
    ok = cambian == 0 and dif <= TOLERANCIA and abs(exactitud_app - meta["exactitud_prueba"]) < 1e-9
    if not ok:
        os.remove(ruta_onnx)
        os.remove(ruta_meta)
        print("FALLA: el modelo de la app no reproduce a Keras; no se escribió nada.")
        sys.exit(1)
    with open(ruta_meta, "w", encoding="utf-8") as f:
        json.dump(salida_meta, f, ensure_ascii=False, indent=1)
    print(f"Escrito {ruta_onnx} ({os.path.getsize(ruta_onnx) / 1e6:.1f} MB) y {ruta_meta}")

    if args.fotos_demo:
        os.makedirs(args.fotos_demo, exist_ok=True)
        demo = []
        pred = prob_app.argmax(1)

        def agregar(k, nota=None):
            f = meta["fotos_prueba"][k]
            c = clases[indice[f["clase"]]]
            nombre = f"{len(demo):02d}_{f['clase'].lower().replace(' ', '_')}{os.path.splitext(f['archivo'])[1]}"
            with open(os.path.join(fotos_dir, f["archivo"]), "rb") as fo, open(os.path.join(args.fotos_demo, nombre), "wb") as fd:
                fd.write(fo.read())
            demo.append({"archivo": nombre, "clase": f["clase"], "nombre": c["nombre"], "familia": c["familia"],
                         "origen": f["original"], "confianza_app": round(float(prob_app[k].max()), 4),
                         **({"nota": nota} if nota else {})})
        for k_clase in range(len(clases)):
            bien = [k for k in range(len(y)) if y[k] == k_clase and pred[k] == k_clase]
            if bien:
                agregar(max(bien, key=lambda j: prob_app[j, k_clase]))
        agregar(int(np.argmin(prob_app.max(1))), "la foto de prueba con menor confianza")
        with open(os.path.join(args.fotos_demo, "fotos_demo.json"), "w", encoding="utf-8") as fh:
            json.dump(demo, fh, ensure_ascii=False, indent=1)
        ruta_zip = os.path.join(args.salida, "fotos_demo.zip")
        with zipfile.ZipFile(ruta_zip, "w") as z:
            for nombre in sorted(os.listdir(args.fotos_demo)):
                z.write(os.path.join(args.fotos_demo, nombre), nombre)
        salida_meta.update({"url_fotos_demo": args.version + "fotos_demo.zip", "md5_fotos_demo": md5(ruta_zip),
                            "fuente_fotos": "50 Types of Car Parts (Kaggle, gpiosenka/car-parts-40-classes), "
                                            "licencia Apache 2.0; partición de prueba de colab_exportar_modelo.ipynb"})
        with open(ruta_meta, "w", encoding="utf-8") as f:
            json.dump(salida_meta, f, ensure_ascii=False, indent=1)
        print(f"{len(demo)} fotos de ejemplo en {args.fotos_demo} y {ruta_zip}")
    print("Todo bien.")


if __name__ == "__main__":
    main()
