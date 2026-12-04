"""Evalúa las tres políticas de decisión del asistente sobre los mismos datos y elige el umbral del agente híbrido.

1. Umbral «actuar» del agente híbrido: validación cruzada estratificada de 5 partes **sobre las 315 frases de
   entrenamiento** (en cada parte se reentrena el preprocesamiento y el clasificador sólo con las otras cuatro). Se elige
   el umbral con mayor utilidad media. Las frases de prueba no intervienen en la elección.
2. Con ese umbral, las tres políticas se miden en las 105 frases de prueba, en los 43 turnos de las diez conversaciones
   del Avance 1 y en las 23 frases de límite de la fase 2.

Uso: python scripts/evaluar_agente.py [salida.json]      (desde la raíz del repositorio)
"""

import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from asistente.agente import AgenteHibrido, Umbrales  # noqa: E402
from asistente.pln import SEMILLA, ModeloIntenciones  # noqa: E402
from asistente_fase1 import BaseConocimiento  # noqa: E402

# utilidad de cada desenlace: responder mal es lo peor («sin respuestas incorrectas»); confirmar cuesta un turno
UTILIDAD = {"correcta": 1.0, "confirma_correcta": 0.5, "pide_dato": 0.5, "fallback": 0.0, "confirma_otra": -0.25,
            "incorrecta": -1.0}
UMBRALES = [round(float(x), 2) for x in np.arange(0.30, 0.61, 0.05)]
MARGENES = [0.0, 0.05, 0.10, 0.15, 0.20]
OBJETO = [False, True]
REJILLA = [(u, m, o) for o in OBJETO for u in UMBRALES for m in MARGENES]


def desenlace(res, esperada):
    """Clasifica la salida del agente para una frase con intención esperada."""
    accion, intencion = res["accion"], res["intencion"]
    if accion == "fallback":
        return "correcta" if esperada == "fuera_de_alcance" else "fallback"
    if accion == "confirmar":
        return "confirma_correcta" if intencion == esperada else "confirma_otra"
    if accion == "pedir_dato":
        return "pide_dato" if intencion == esperada else "incorrecta"
    return "correcta" if intencion == esperada else "incorrecta"


def resumen(desenlaces):
    n = len(desenlaces)
    c = Counter(desenlaces)
    actuo = c["correcta"] + c["incorrecta"]
    return {"n": n, **{k: c[k] for k in UTILIDAD}, "utilidad_media": round(sum(UTILIDAD[d] for d in desenlaces) / n, 4),
            "exactitud": round(c["correcta"] / n, 4),
            "precision_al_actuar": round(c["correcta"] / actuo, 4) if actuo else None,
            "tasa_fallback": round(c["fallback"] / n, 4),
            "tasa_confirmacion": round((c["confirma_correcta"] + c["confirma_otra"]) / n, 4),
            "tasa_error": round(c["incorrecta"] / n, 4)}


def frases_sueltas(agente, frases, esperadas):
    salida = []
    for texto, esperada in zip(frases, esperadas):
        agente.reiniciar()
        res = agente.atender(texto=texto)
        aceptables = esperada if isinstance(esperada, (list, set, tuple)) else [esperada]
        ds = [desenlace(res, e) for e in aceptables]
        mejor = max(ds, key=lambda d: UTILIDAD[d])
        salida.append((texto, aceptables, res["accion"], res["intencion"], res["capa"], mejor))
    return salida


def por_intencion(filas):
    """Recall por intención (la frase terminó «correcta») y precisión al actuar (de lo que respondió con esa intención,
    cuánto era esa intención). El fallback cuenta como respuesta de fuera_de_alcance."""
    salida = {}
    for i in sorted({f[1][0] for f in filas}):
        suyas = [f for f in filas if f[1][0] == i]
        actuo = [f for f in filas if f[3] == i and f[2] in ("responder", "fallback")]
        salida[i] = {"n": len(suyas), "recall": round(sum(f[-1] == "correcta" for f in suyas) / len(suyas), 3),
                     "precision": round(sum(f[1][0] == i for f in actuo) / len(actuo), 3) if actuo else None}
    return salida


def conversaciones(agente, pruebas):
    filas = []
    for c in pruebas["funcionales"]:
        agente.reiniciar()
        for t in c["turnos"]:
            res = agente.atender(texto=t["usuario"])
            ok = res["accion"] in ("responder", "fallback") and res["intencion"] == t["intencion"] \
                and t.get("contiene", "") in res["respuesta"]
            filas.append({"conv": c["id"], "usuario": t["usuario"], "esperada": t["intencion"], "accion": res["accion"],
                          "intencion": res["intencion"], "capa": res["capa"], "ok": ok, "escalar": res["escalar"]})
    return filas


def main():
    salida_json = sys.argv[1] if len(sys.argv) > 1 else None
    base, catalogo = BaseConocimiento().leer()
    modelo = ModeloIntenciones(base)
    with open("pruebas/conversaciones.json", encoding="utf-8") as f:
        pruebas = json.load(f)
    with open("pruebas/frases_limite_fase2.json", encoding="utf-8") as f:
        limite = json.load(f)["frases"]

    # 1. umbral por validación cruzada sobre el entrenamiento
    partes = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    X, y = np.array(modelo.X_ent, dtype=object), np.array(modelo.y_ent, dtype=object)
    util = {r: [] for r in REJILLA}
    util_base = {"reglas": [], "clasificador": []}
    for k, (ent, val) in enumerate(partes.split(X, y)):
        m = ModeloIntenciones(base, X_ent=X[ent], y_ent=y[ent])
        for u, mg, o in REJILLA:
            ag = AgenteHibrido(base, catalogo, m, umbrales=Umbrales(actuar=u, margen=mg, exigir_objeto=o))
            util[(u, mg, o)] += [UTILIDAD[f[-1]] for f in frases_sueltas(ag, X[val], y[val])]
        for politica in util_base:
            ag = AgenteHibrido(base, catalogo, m, politica=politica)
            util_base[politica] += [UTILIDAD[f[-1]] for f in frases_sueltas(ag, X[val], y[val])]
        print(f"  parte {k + 1}/5 lista", flush=True)
    medias = {r: round(float(np.mean(v)), 4) for r, v in util.items()}
    # empate: el margen más chico y el umbral más cercano a 0.5
    elegido_u, elegido_m, elegido_o = max(REJILLA, key=lambda r: (medias[r], -r[1], -abs(r[0] - 0.5)))
    print("Utilidad media en validación cruzada (umbral, margen), sin y con exigir objeto:")
    for o in OBJETO:
        print(f" exigir_objeto={o}")
        for u in UMBRALES:
            print(f"  {u:.2f}: " + "  ".join(f"m{mg:.2f}={medias[(u, mg, o)]:.3f}" for mg in MARGENES))
    print(f"Elegidos: actuar {elegido_u} · margen {elegido_m} · exigir_objeto {elegido_o}")
    cv_base = {p: round(float(np.mean(v)), 4) for p, v in util_base.items()}
    print(f"Utilidad en validación cruzada · reglas {cv_base['reglas']} · clasificador (fase 2) "
          f"{cv_base['clasificador']} · híbrido elegido {medias[(elegido_u, elegido_m, elegido_o)]}")

    # 2. las tres políticas con el modelo desplegado
    resultados = {"umbral_actuar": elegido_u, "margen": elegido_m, "exigir_objeto": elegido_o,
                  "cv_utilidad": {f"{u:.2f}|{mg:.2f}|{o}": v for (u, mg, o), v in medias.items()},
                  "cv_utilidad_politicas": {**cv_base, "hibrida": medias[(elegido_u, elegido_m, elegido_o)]},
                  "exactitud_modelo_calibrado_prueba": round(modelo.exactitud_prueba, 4), "politicas": {}}
    for politica in ("reglas", "clasificador", "hibrida"):
        ag = AgenteHibrido(base, catalogo, modelo, politica=politica,
                           umbrales=Umbrales(actuar=elegido_u, margen=elegido_m, exigir_objeto=elegido_o))
        prueba = frases_sueltas(ag, modelo.X_pru, modelo.y_pru)
        lim = frases_sueltas(ag, [f["texto"] for f in limite], [f["aceptables"] for f in limite])
        conv = conversaciones(ag, pruebas)
        resultados["politicas"][politica] = {
            "prueba_105": resumen([f[-1] for f in prueba]),
            "limite_23": resumen([f[-1] for f in lim]),
            "turnos_43": {"correctos": sum(f["ok"] for f in conv), "n": len(conv),
                          "fallas": [f for f in conv if not f["ok"]]},
            "por_intencion_prueba": por_intencion(prueba),
            "detalle_prueba": [list(f) for f in prueba if f[-1] != "correcta"],
            "detalle_limite": [list(f) for f in lim if f[-1] != "correcta"],
            "capas_prueba": dict(Counter(f[4] for f in prueba)),
        }
        r = resultados["politicas"][politica]
        print(f"\n== {politica} ==")
        print(f"  prueba (105): {r['prueba_105']}")
        print(f"  límite (23):  {r['limite_23']}")
        print(f"  43 turnos: {r['turnos_43']['correctos']}/{r['turnos_43']['n']}")
        for f in r["turnos_43"]["fallas"]:
            print(f"    conv. {f['conv']} «{f['usuario']}»: esperada {f['esperada']}, {f['accion']} {f['intencion']} ({f['capa']})")
    if salida_json:
        with open(salida_json, "w", encoding="utf-8") as f:
            json.dump(resultados, f, ensure_ascii=False, indent=1)
        print("\nResultados en", salida_json)


if __name__ == "__main__":
    main()
