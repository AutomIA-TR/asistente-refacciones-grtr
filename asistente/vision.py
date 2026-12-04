"""Módulo de visión: el clasificador de piezas de la fase 2 (ResNet50 con transferencia de aprendizaje) servido con
ONNX Runtime, sin TensorFlow.

El modelo se entrena en Colab (colab_exportar_modelo.ipynb), se exporta a .keras y se convierte a ONNX con
scripts/convertir_modelo.py, que comprueba que el ONNX da las mismas probabilidades que Keras en las 290 fotos de prueba.
El preprocesamiento repite el de la fase 2: decodificar en RGB, redimensionar a 224 × 224 con interpolación bilineal
(como tf.image.resize) y preprocess_input de ResNet50 (RGB a BGR y resta de la media de ImageNet). Los JPEG se decodifican
como TensorFlow (libjpeg-turbo con la DCT rápida, vía simplejpeg): con Pillow los píxeles difieren hasta en 5 niveles y en
las 290 fotos de prueba eso cambiaba la clase de una.
"""

import io
import json

import numpy as np
import simplejpeg
from PIL import Image, ImageOps, UnidentifiedImageError

MEDIA_IMAGENET_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)
MAX_BYTES = 8 * 1024 * 1024          # 8 MB por foto
MAX_PIXELES = 40_000_000             # protección contra imágenes gigantes (bombas de descompresión)
Image.MAX_IMAGE_PIXELS = MAX_PIXELES
# orientación EXIF → transposición (la misma tabla que ImageOps.exif_transpose)
TRANSPONER = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
              5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
              8: Image.Transpose.ROTATE_90}


def decodificar_jpeg_como_tf(datos):
    """JPEG → RGB uint8 idéntico a tf.io.decode_image (DCT rápida, sin el upsampling rápido); None si no se puede."""
    try:
        return simplejpeg.decode_jpeg(datos, colorspace="RGB", fastdct=True, fastupsample=False)
    except Exception:  # noqa: BLE001 — JPEG raro (CMYK, progresivo dañado): lo decodifica Pillow
        return None


class ErrorImagen(ValueError):
    """La foto no se puede usar: vacía, muy grande o no es una imagen."""

    def __init__(self, mensaje, codigo):
        super().__init__(mensaje)
        self.codigo = codigo          # 400, 413 o 415, como lo devuelve la API


def _pesos_bilineales(n_ent, n_sal):
    """Índices y pesos de tf.image.resize bilineal (half_pixel_centers, sin antialias) en un eje."""
    escala = n_ent / n_sal
    pos = (np.arange(n_sal, dtype=np.float64) + 0.5) * escala - 0.5
    piso = np.floor(pos)
    bajo = np.maximum(piso, 0).astype(np.int64)
    alto = np.minimum(np.ceil(pos), n_ent - 1).astype(np.int64)
    return bajo, alto, (pos - piso).astype(np.float32)


def redimensionar_bilineal(img, alto, ancho):
    """Redimensiona un arreglo HxWx3 como tf.image.resize(method='bilinear'); devuelve float32."""
    x = img.astype(np.float32)
    if x.shape[0] == alto and x.shape[1] == ancho:
        return x
    y0, y1, ly = _pesos_bilineales(x.shape[0], alto)
    x0, x1, lx = _pesos_bilineales(x.shape[1], ancho)
    arriba = x[y0][:, x0] + (x[y0][:, x1] - x[y0][:, x0]) * lx[None, :, None]
    abajo = x[y1][:, x0] + (x[y1][:, x1] - x[y1][:, x0]) * lx[None, :, None]
    return arriba + (abajo - arriba) * ly[:, None, None]


def preprocesar_resnet50(x):
    """keras.applications.resnet50.preprocess_input (modo caffe): RGB a BGR y resta de la media de ImageNet."""
    return x[..., ::-1] - MEDIA_IMAGENET_BGR


class ClasificadorPiezas:
    """Identifica la pieza de una foto entre las 10 clases de la fase 2."""

    def __init__(self, ruta_modelo="modelos/piezas_resnet50.onnx", ruta_meta="modelos/piezas_resnet50.json", hilos=2):
        import onnxruntime as ort

        with open(ruta_meta, encoding="utf-8") as f:
            self.meta = json.load(f)
        self.clases = self.meta["clases"]            # [{"clase", "nombre", "familia"}], en el orden de la salida
        self.tamano = int(self.meta.get("tamano", 224))
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = hilos
        self.sesion = ort.InferenceSession(ruta_modelo, sess_options=opciones, providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name
        n_salida = self.sesion.get_outputs()[0].shape[-1]
        if n_salida != len(self.clases):
            raise ValueError(f"El modelo tiene {n_salida} salidas y los metadatos {len(self.clases)} clases")

    @staticmethod
    def abrir(datos):
        """Bytes de una foto → arreglo RGB uint8. Lanza ErrorImagen si no sirve."""
        if not datos:
            raise ErrorImagen("La foto llegó vacía.", 400)
        if len(datos) > MAX_BYTES:
            raise ErrorImagen(f"La foto pesa {len(datos) / 1e6:.1f} MB; el máximo es {MAX_BYTES // 1024 // 1024} MB.", 413)
        try:
            with Image.open(io.BytesIO(datos)) as img:
                if img.format == "JPEG":
                    rgb = decodificar_jpeg_como_tf(datos)
                    if rgb is not None:
                        metodo = TRANSPONER.get(img.getexif().get(0x0112, 1))   # fotos de celular: orientación
                        return np.asarray(Image.fromarray(rgb).transpose(metodo)) if metodo else rgb
                img = ImageOps.exif_transpose(img)    # fotos de celular: respeta la orientación de la cámara
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as e:
            raise ErrorImagen("El archivo no es una imagen que pueda leer (usa JPG o PNG).", 415) from e

    def preparar(self, rgb):
        x = redimensionar_bilineal(rgb, self.tamano, self.tamano)
        x = preprocesar_resnet50(x)
        return np.ascontiguousarray(x[None, ...], dtype=np.float32)

    def probabilidades_lote(self, lote):
        return self.sesion.run(None, {self.entrada: lote})[0]

    def clasificar(self, datos):
        """Bytes de una foto → [(índice, probabilidad), ...] de mayor a menor."""
        probs = self.probabilidades_lote(self.preparar(self.abrir(datos)))[0]
        orden = np.argsort(-probs)
        return [(int(k), float(probs[k])) for k in orden]
