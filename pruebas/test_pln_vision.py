"""El PLN reproduce la fase 2, y el preprocesamiento de fotos reproduce a TensorFlow sin TensorFlow."""

import base64
import hashlib
import io
import json
import os

import numpy as np
import pytest
from PIL import Image

from asistente.vision import ClasificadorPiezas, ErrorImagen, MAX_BYTES, preprocesar_resnet50, redimensionar_bilineal
from conftest import DATOS_PRUEBA, META_MINIMO, MODELO_MINIMO


# --- PLN ------------------------------------------------------------------------------------------------------------
def test_particion_y_exactitud_de_la_fase2(servicios_texto):
    pln = servicios_texto.pln
    assert (len(pln.X_ent), len(pln.X_pru)) == (315, 105)
    assert round(pln.exactitud_prueba * 105) == 90          # 0.857, la exactitud del modelo calibrado en la fase 2


@pytest.mark.parametrize("texto, esperado", [
    ("bomva de gazolina para tzuru", "zpieza zvehiculo"),
    ("¿Tienen la BE-1126 para un Jetta 2005?", "zref zvehiculo zanio"),
    ("¿No aceptan depósito bancario?", "no acept deposit bancari"),
    ("Busco bombas de dirección para la lobo 2012", "busc zpieza zvehiculo zanio"),
])
def test_preprocesamiento_igual_que_el_notebook(servicios_texto, texto, esperado):
    assert servicios_texto.pln.pre.procesar(texto) == esperado


def test_probabilidades_ordenadas_y_suman_uno(servicios_texto):
    probs = servicios_texto.pln.probabilidades("busco bomba de gasolina para sentra 2012")
    assert probs[0][0] == "buscar_pieza"
    assert all(a[1] >= b[1] for a, b in zip(probs, probs[1:]))
    assert abs(sum(p for _, p in probs) - 1) < 1e-6


def test_sin_evidencia_cuando_ninguna_palabra_es_conocida(servicios_texto):
    assert servicios_texto.pln.terminos_conocidos("¿tienen balatas?") == []
    assert "zpieza" in servicios_texto.pln.terminos_conocidos("busco una bomba de gasolina")


# --- visión ---------------------------------------------------------------------------------------------------------
def _referencias():
    """Entradas regeneradas con RandomState(3) (secuencia fija) y salidas de TensorFlow guardadas en el JSON."""
    with open(os.path.join(DATOS_PRUEBA, "referencias_tf.json")) as f:
        datos = json.load(f)
    rng = np.random.RandomState(datos["semilla"])
    ref = {}
    for k, c in enumerate(datos["casos"]):
        ref[f"x{k}"] = rng.randint(0, 256, (*c["entrada"], 3)).astype(np.uint8)
        ref[f"y{k}"] = np.array(c["y"], dtype=np.float32).reshape(c["y_forma"])
        ref[f"paso{k}"] = c["paso"]
    ref["pre_x"] = rng.uniform(0, 255, (1, 4, 5, 3)).astype(np.float32)
    ref["pre_y"] = np.array(datos["pre_y"], dtype=np.float32).reshape(1, 4, 5, 3)
    return ref


REF = _referencias()


@pytest.mark.parametrize("k, tam", [(0, (7, 9)), (1, (19, 23)), (2, (224, 224)), (3, (224, 224))])
def test_redimensionado_igual_que_tf_image_resize(k, tam):
    paso = REF[f"paso{k}"]
    y = redimensionar_bilineal(REF[f"x{k}"], *tam)[::paso, ::paso]
    assert y.shape == REF[f"y{k}"].shape
    assert np.abs(y - REF[f"y{k}"]).max() < 0.01          # una centésima de nivel de gris: redondeo de float32


def test_224_no_se_toca():
    x = np.random.RandomState(0).randint(0, 256, (224, 224, 3)).astype(np.uint8)
    assert np.array_equal(redimensionar_bilineal(x, 224, 224), x.astype(np.float32))


@pytest.fixture(scope="module")
def vision_minima():
    return ClasificadorPiezas(MODELO_MINIMO, META_MINIMO)


def test_preprocess_input_igual_que_keras():
    assert np.abs(preprocesar_resnet50(REF["pre_x"]) - REF["pre_y"]).max() < 1e-3      # guardado con 3 decimales


def png(tam=(50, 40), modo="RGB", color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new(modo, tam, color if modo == "RGB" else color + (128,)).save(buf, format="PNG")
    return buf.getvalue()


def test_clasifica_y_devuelve_10_probabilidades(vision_minima):
    probs = vision_minima.clasificar(png())
    assert len(probs) == 10 and abs(sum(p for _, p in probs) - 1) < 1e-5
    assert all(a[1] >= b[1] for a, b in zip(probs, probs[1:]))


def test_png_con_transparencia_y_orientacion_exif(vision_minima):
    assert vision_minima.abrir(png(modo="RGBA", color=(1, 2, 3))).shape == (40, 50, 3)
    img = Image.new("RGB", (60, 30), (10, 20, 30))
    exif = img.getexif()
    exif[0x0112] = 6                                      # la cámara la guardó girada 90°
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    assert vision_minima.abrir(buf.getvalue()).shape == (60, 30, 3)


def test_jpeg_se_decodifica_igual_que_tensorflow():
    """Con Pillow los píxeles difieren hasta en 5 niveles; en las 290 fotos de prueba eso cambiaba la clase de una."""
    ref = json.load(open(os.path.join(DATOS_PRUEBA, "jpeg_tf.json"), encoding="utf-8"))
    rgb = ClasificadorPiezas.abrir(base64.b64decode(ref["jpeg_base64"]))
    assert list(rgb.shape) == ref["forma"] and ref["md5_tf"] != ref["md5_pillow"]
    assert hashlib.md5(np.ascontiguousarray(rgb).tobytes()).hexdigest() == ref["md5_tf"]


@pytest.mark.parametrize("datos, codigo", [(b"", 400), (b"texto que no es foto", 415),
                                           (b"\xff\xd8" + b"0" * 100, 415), (b"x" * (MAX_BYTES + 1), 413)])
def test_fotos_que_no_sirven(datos, codigo):
    with pytest.raises(ErrorImagen) as e:
        ClasificadorPiezas.abrir(datos)
    assert e.value.codigo == codigo


def test_metadatos_y_modelo_deben_coincidir(tmp_path):
    (tmp_path / "m.json").write_text('{"tamano": 224, "clases": [{"clase": "A", "nombre": "a", "familia": null}]}')
    with pytest.raises(ValueError, match="10 salidas"):
        ClasificadorPiezas(MODELO_MINIMO, str(tmp_path / "m.json"))


@pytest.mark.skipif(not os.path.exists("modelos/piezas_resnet50.onnx") or not os.path.exists("datos/fotos_demo"),
                    reason="sin el modelo real ni las fotos de ejemplo en disco")
def test_modelo_real_y_fotos_de_ejemplo():
    v = ClasificadorPiezas()
    assert v.meta["verificacion"]["fotos_que_cambian"] == 0
    with open("datos/fotos_demo/fotos_demo.json", encoding="utf-8") as f:
        demos = json.load(f)
    for d in demos:
        with open(os.path.join("datos/fotos_demo", d["archivo"]), "rb") as f:
            k, p = v.clasificar(f.read())[0]
        assert abs(p - d["confianza_app"]) < 1e-3
        if not d.get("nota"):
            assert v.clases[k]["clase"] == d["clase"]
