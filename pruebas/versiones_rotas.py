"""Banco de versiones rotas: cada una estropea una decisión del código a propósito, y las pruebas tienen que fallar.

Una versión cuenta como cazada sólo si pytest corre y termina con pruebas fallidas («N failed»); si se cae antes (error al
importar o al reunir las pruebas), cuenta como FALLA del banco, no como cazada. La última línea es «Todo bien.» o
«FALLARON N».

Uso, desde la raíz del repositorio: python pruebas/versiones_rotas.py
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

ROTAS = [
    ("asistente/agente.py", "        if sin_evidencia:\n", "        if False:\n",
     "sin la capa reactiva cuando el clasificador no reconoce ninguna palabra («adiós»)"),
    ("asistente/agente.py", "            if regla in (i1, i2):\n", "            if False:\n",
     "sin el desempate de las reglas («¿cuánto es el total?»)"),
    ("asistente/agente.py", "    exigir_objeto: bool = True", "    exigir_objeto: bool = False",
     "buscar una pieza que no se reconoce («¿tienen balatas?»)"),
    ("asistente/agente.py", "    fallos_para_escalar: int = 2", "    fallos_para_escalar: int = 99",
     "nunca ofrece un asesor después de fallar"),
    ("asistente/agente.py", '        afirma = t in AFIRMA or t.startswith(("si ", "claro", "correcto"))',
     "        afirma = False", "no entiende el «sí» de una confirmación"),
    ("asistente/agente.py", '            self.vehiculo = (ent["vehiculo"], ent["anio"])', "            pass",
     "olvida el vehículo entre turnos"),
    ("asistente/agente.py", '        if pa < self.u.imagen:', '        if pa < 0:', "no duda de una foto con confianza baja"),
    ("asistente/agente.py", '            incompleta = self._regla_incompleta(corregido, ent)\n            if incompleta:',
     '            incompleta = None\n            if incompleta:', "no pide el dato que le falta a la intención"),
    ("asistente/api.py", "MAX_TEXTO = 500", "MAX_TEXTO = 5000", "acepta mensajes de cualquier largo"),
    ("asistente/api.py", "        if servicios.vision is None:\n            raise ErrorAPI(503",
     "        if False:\n            raise ErrorAPI(503", "sin aviso cuando no hay clasificador de piezas"),
    ("asistente/api.py", "        agente, candado = sesiones.obtener(sesion)",
     '        agente, candado = sesiones.obtener("compartida")', "todas las conversaciones comparten estado"),
    ("asistente/api.py", '**({"texto": texto} if GUARDAR_TEXTO else {})', '"texto": texto',
     "la bitácora guarda el texto del cliente"),
    ("asistente/monitoreo.py", "            if codigo >= 400:", "            if codigo >= 600:",
     "el monitoreo no cuenta los errores"),
    ("asistente/vision.py", "    return x[..., ::-1] - MEDIA_IMAGENET_BGR", "    return x - MEDIA_IMAGENET_BGR",
     "no pasa de RGB a BGR como ResNet50"),
    ("asistente/vision.py", "(np.arange(n_sal, dtype=np.float64) + 0.5) * escala - 0.5",
     "np.arange(n_sal, dtype=np.float64) * escala", "redimensiona sin centros de píxel, distinto de TensorFlow"),
    ("asistente/vision.py", "        if len(datos) > MAX_BYTES:", "        if False:", "acepta fotos de cualquier tamaño"),
    ("asistente/pln.py", "textos, etiquetas, test_size=0.25, random_state=SEMILLA", "textos, etiquetas, test_size=0.2, "
     "random_state=SEMILLA", "otra partición: el modelo desplegado ya no es el evaluado"),
    ("asistente/servidor.py", "    if h.hexdigest() != md5_esperado:", "    if False:",
     "usa un modelo bajado sin comprobar su md5"),
    ("streamlit_app.py", "        except requests.ConnectionError:", "        except requests.Timeout:",
     "la interfaz no maneja una API caída"),
    ("asistente/agente.py", "and (sin_evidencia or not self.familia_en_curso)):", "and not self.familia_en_curso):",
     "supone que una pieza desconocida es la pieza en curso («¿tienen balatas?» a media conversación)"),
    ("asistente/agente.py", "            if desconocidas:\n", "            if False:\n",
     "responde precio o compatibilidad de una pieza que no está en el catálogo («busco balatas para tsuru 2005»)"),
    ("asistente/vision.py", 'colorspace="RGB", fastdct=True, fastupsample=False)',
     'colorspace="RGB", fastdct=False, fastupsample=False)', "decodifica el JPEG distinto de TensorFlow"),
]
COPIAR = ["asistente", "pruebas", "datos", "asistente_fase1.py", "streamlit_app.py", ".streamlit"]


def preparar(raiz, destino):
    for nombre in COPIAR:
        origen = os.path.join(raiz, nombre)
        if os.path.isdir(origen):
            shutil.copytree(origen, os.path.join(destino, nombre), ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(origen, destino)


def correr(destino):
    r = subprocess.run([sys.executable, "-m", "pytest", "pruebas", "-q", "-x", "-p", "no:cacheprovider",
                        "--ignore=pruebas/versiones_rotas.py"], cwd=destino, capture_output=True, text=True, timeout=600)
    ultima = [l for l in r.stdout.strip().splitlines() if l.strip()][-1] if r.stdout.strip() else r.stderr[-200:]
    return r.returncode, ultima


def main():
    raiz = os.getcwd()
    fallas = 0
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "base")
        os.makedirs(base)
        preparar(raiz, base)
        codigo, ultima = correr(base)
        print(f"Versión buena: {ultima}")
        if codigo != 0:
            print("FALLA: la versión buena no pasa; el banco no sirve así.")
            print("FALLARON 1")
            return 1
        for k, (archivo, viejo, nuevo, que) in enumerate(ROTAS, 1):
            destino = os.path.join(tmp, f"rota{k:02d}")
            shutil.copytree(base, destino)
            ruta = os.path.join(destino, archivo)
            texto = open(ruta, encoding="utf-8").read()
            if texto.count(viejo) != 1:
                print(f"  FALLA rota {k:02d} ({que}): el texto a estropear aparece {texto.count(viejo)} veces")
                fallas += 1
                continue
            roto = texto.replace(viejo, nuevo)
            assert roto != texto
            open(ruta, "w", encoding="utf-8").write(roto)
            codigo, ultima = correr(destino)
            cazada = codigo != 0 and re.search(r"\b\d+ failed\b", ultima) and " error" not in ultima
            print(f"  {'ok   ' if cazada else 'FALLA'} rota {k:02d} · {que}: {ultima}")
            fallas += 0 if cazada else 1
            shutil.rmtree(destino)
    print("Todo bien." if fallas == 0 else f"FALLARON {fallas}")
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
