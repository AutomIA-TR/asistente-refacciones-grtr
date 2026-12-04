"""Módulo de PLN del asistente: el preprocesamiento y el clasificador de intenciones de la fase 2.

La clase PreprocesadorPLN y sus constantes están copiadas sin cambios de la celda 10 de asistente_fase2.ipynb (sección 5).
El modelo es el que eligió la fase 2 (bolsa de palabras + SVM lineal, sección 7), con las probabilidades calibradas de la
sección 13, y se entrena con la misma partición (75 % / 25 %, semilla 42): el modelo desplegado es el mismo que se evaluó.
"""

import json
import re

import nltk

RECURSOS_NLTK = {"punkt_tab": "tokenizers/punkt_tab/spanish/", "stopwords": "corpora/stopwords/spanish",
                 "cess_esp": "corpora/cess_esp"}


def asegurar_nltk():
    """Baja sólo los recursos de NLTK que falten (en el primer arranque del servidor)."""
    faltaban = []
    for recurso, ruta in RECURSOS_NLTK.items():
        try:
            nltk.data.find(ruta)
        except LookupError:
            faltaban.append(recurso)
            nltk.download(recurso, quiet=True, raise_on_error=True)
    return faltaban


asegurar_nltk()

from asistente_fase1 import sin_acentos  # noqa: E402  (después de tener los recursos de NLTK)

# ---- Desde aquí y hasta ModeloIntenciones: copia literal de la celda 10 de asistente_fase2.ipynb -------------------
import difflib
from nltk.corpus import cess_esp, stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize

# negaciones y palabras de pregunta: están en la lista de NLTK, pero cambian la intención (se eligió con validación cruzada)
PROTEGIDAS = {"no", "ni", "sin", "nunca", "que", "cual", "cuales", "quien", "quienes", "cuanto", "cuanta", "cuantos",
              "cuantas", "como", "cuando", "donde"}
ETIQUETAS = {"zref", "zanio", "znum", "zvehiculo", "zpieza"}
# léxico del español (corpus CESS-ESP de NLTK): una palabra que existe no se corrige, aunque no esté en el entrenamiento
LEXICO = {sin_acentos(w.lower()) for w in cess_esp.words() if w.isalpha()}


class PreprocesadorPLN:
    """Normalización, tokenización, palabras vacías y stemming; cada etapa se puede apagar para medir su efecto."""

    def __init__(self, base, corregir=True, quitar_vacias=True, raices=True, etiquetas=True, protegidas=PROTEGIDAS):
        self.stemmer = SnowballStemmer("spanish")
        self.corregir_on, self.quitar_vacias, self.raices_on, self.etiquetas = corregir, quitar_vacias, raices, etiquetas
        self.vacias = {sin_acentos(p) for p in stopwords.words("spanish")} - set(protegidas)
        variantes = [sin_acentos(v) for vs in base["vehiculos"].values() for v in vs]
        self.con_guion = {v: v.replace("-", "") for v in variantes if "-" in v}
        self.vehiculos = {v.replace("-", "") for v in variantes}
        nombres = [s for lista in base["familias"].values() for s in lista] + list(base["genericos"])
        sec = [[w for w in self.tokenizar(self.normalizar(s, etiquetas=False)) if w not in self.vacias] for s in nombres]
        self.piezas_raiz = sorted({tuple(self.stemmer.stem(w) for w in s) for s in sec}, key=len, reverse=True)
        self.piezas_token = sorted({tuple(s) for s in sec}, key=len, reverse=True)
        self.base_vocab = {w for s in sec for w in s} | self.vehiculos | self.vacias | set(protegidas)
        self.vocabulario = sorted(self.base_vocab)

    def ajustar(self, frases):
        """El vocabulario de la corrección sale sólo de las frases de entrenamiento."""
        palabras = {w for f in frases for w in self.tokenizar(self.normalizar(f))}
        self.vocabulario = sorted(self.base_vocab | {w for w in palabras if w not in ETIQUETAS})
        self._conocidas = set(self.vocabulario) | LEXICO
        self._raices_conocidas = {self.stemmer.stem(w) for w in self._conocidas}
        return self

    def normalizar(self, texto, etiquetas=None):
        etiquetas = self.etiquetas if etiquetas is None else etiquetas
        t = re.sub(r"[^a-z0-9\s-]", " ", sin_acentos(texto.lower()))
        for v, sin_guion in self.con_guion.items():
            t = re.sub(r"\b" + re.escape(v) + r"\b", sin_guion, t)
        if etiquetas:
            t = re.sub(r"\b[a-z]{2}-?\d{4}\b", " zref ", t)
            t = re.sub(r"\b(19[5-9]\d|20[0-4]\d)\b", " zanio ", t)
            t = re.sub(r"\b\d+\b", " znum ", t)
        return re.sub(r"[\s-]+", " ", t).strip()

    @staticmethod
    def tokenizar(texto):
        return [t for t in word_tokenize(texto, language="spanish") if re.search(r"[a-z0-9]", t)]

    def corregir(self, palabra):
        if not self.corregir_on or palabra in ETIQUETAS or len(palabra) < 4 or not palabra.isalpha():
            return palabra
        if palabra in self._conocidas or self.stemmer.stem(palabra) in self._raices_conocidas:
            return palabra
        parecidas = difflib.get_close_matches(palabra, self.vocabulario, n=1, cutoff=0.8)
        return parecidas[0] if parecidas else palabra

    def corregir_texto(self, texto):
        """El mensaje corregido, sin etiquetas, para que el extractor de entidades de la fase 1 lo lea."""
        limpio = re.sub(r"[^a-z0-9\s-]", " ", sin_acentos(texto.lower()))   # conserva el guion de las referencias
        return " ".join(self.corregir(p) for p in limpio.split())

    @staticmethod
    def etiquetar_piezas(seq, piezas):
        salida, i = [], 0
        while i < len(seq):
            for p in piezas:
                if p and tuple(seq[i:i + len(p)]) == p:
                    salida.append("zpieza")
                    i += len(p)
                    break
            else:
                salida.append(seq[i])
                i += 1
        return salida

    def etapas(self, texto):
        norm = self.normalizar(texto)
        tokens = self.tokenizar(norm)
        corregidos = [self.corregir(t) for t in tokens]
        if self.etiquetas:
            corregidos = ["zvehiculo" if t in self.vehiculos else t for t in corregidos]
        sin_vacias = [t for t in corregidos if not (self.quitar_vacias and t in self.vacias)]
        if self.raices_on:
            finales = [t if t in ETIQUETAS else self.stemmer.stem(t) for t in sin_vacias]
            piezas = self.piezas_raiz
        else:
            finales, piezas = list(sin_vacias), self.piezas_token
        if self.etiquetas:
            finales = self.etiquetar_piezas(finales, piezas)
        return {"normalizado": norm, "tokens": tokens, "corregidos": corregidos, "sin_vacias": sin_vacias, "final": finales}

    def procesar(self, texto):
        return " ".join(self.etapas(texto)["final"])


# ---- Fin de la copia literal ----------------------------------------------------------------------------------------

from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

SEMILLA = 42


class ModeloIntenciones:
    """Clasificador de intenciones de la fase 2: BoW (palabras y pares) + SVM lineal con probabilidades calibradas."""

    def __init__(self, base, ruta_frases="datos/intenciones_entrenamiento.json", X_ent=None, y_ent=None):
        """Sin X_ent/y_ent, usa la partición de la fase 2; con ellas (validación cruzada), entrena sólo con esas frases."""
        with open(ruta_frases, encoding="utf-8") as f:
            datos = json.load(f)
        self.intenciones = datos["intenciones"]
        textos = [d["texto"] for d in datos["frases"]]
        etiquetas = [d["intencion"] for d in datos["frases"]]
        if X_ent is None:
            self.X_ent, self.X_pru, self.y_ent, self.y_pru = train_test_split(
                textos, etiquetas, test_size=0.25, random_state=SEMILLA, stratify=etiquetas)
        else:
            self.X_ent, self.y_ent, self.X_pru, self.y_pru = list(X_ent), list(y_ent), [], []
        self.pre = PreprocesadorPLN(base).ajustar(self.X_ent)
        p_ent = [self.pre.procesar(t) for t in self.X_ent]
        svm = Pipeline([("vector", CountVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", lowercase=False)),
                        ("modelo", LinearSVC(random_state=SEMILLA))])
        self.modelo = CalibratedClassifierCV(svm, cv=5, method="sigmoid").fit(p_ent, self.y_ent)
        # vocabulario de todo el entrenamiento: si un mensaje no trae ni un término de aquí, el clasificador no tiene evidencia
        self.vocabulario = CountVectorizer(ngram_range=(1, 2), token_pattern=r"\S+", lowercase=False).fit(p_ent)
        self.clases = [str(c) for c in self.modelo.classes_]
        self.exactitud_prueba = (accuracy_score(self.y_pru, self.modelo.predict([self.pre.procesar(t) for t in self.X_pru]))
                                 if self.X_pru else None)

    def terminos_conocidos(self, texto):
        """Los términos del mensaje preprocesado que el clasificador vio al entrenar."""
        fila = self.vocabulario.transform([self.pre.procesar(texto)])
        nombres = self.vocabulario.get_feature_names_out()
        return [str(nombres[j]) for j in fila.indices]

    def terminos_desconocidos(self, texto):
        """Las palabras del mensaje preprocesado que el clasificador nunca vio, sin contar las etiquetas de entidades."""
        vocab = self.vocabulario.vocabulary_
        return [t for t in self.pre.procesar(texto).split() if t not in ETIQUETAS and t not in vocab]

    def probabilidades(self, texto):
        """Probabilidad de cada intención, de mayor a menor: [(intención, p), ...]."""
        probs = self.modelo.predict_proba([self.pre.procesar(texto)])[0]
        return sorted(zip(self.clases, (float(p) for p in probs)), key=lambda x: -x[1])
