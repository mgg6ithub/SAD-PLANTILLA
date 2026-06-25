# -*- coding: utf-8 -*-
"""
Plantilla 2: modelos NO SUPERVISADOS (no hay columna clase, el modelo busca
estructura por su cuenta). Cubre las dos cosas de la 2a parte del examen:

  * CLUSTER : agrupacion con K-means sobre datos numericos (puntos).
  * TOPICS  : topic modeling con LDA sobre textos (descubrir temas).

A diferencia de la plantilla 1 (supervisada), aqui NO se entrena con etiquetas
ni se mide accuracy: no hay "respuesta correcta". Se evalua de otra forma
(silhouette en clustering, palabras coherentes por topico en LDA).

Uso:
  K-means sobre puntos:
    python plantilla2.py --mode cluster --file puntos_clustering.csv --k 3

  LDA topic modeling sobre textos:
    python plantilla2.py --mode topics --file textos_topics.csv --text-col texto --k 2
"""

import argparse
import math
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

RANDOM_STATE = 42


def parse_args():
    p = argparse.ArgumentParser(description="Modelos no supervisados: clustering y topic modeling.")
    p.add_argument("--mode", required=True, choices=["cluster", "topics"],
                   help="cluster = K-means sobre numeros; topics = LDA sobre textos")
    p.add_argument("--file", required=True, help="Ruta del CSV de entrada")
    p.add_argument("--k", type=int, default=3,
                   help="Numero de grupos (clusters) o de topicos. OJO: lo eliges TU.")
    p.add_argument("--output", default="resultado.csv",
                   help="CSV de salida con la columna de cluster/topico asignado")
    # Solo para topics:
    p.add_argument("--text-col", help="Nombre de la columna que contiene el texto (modo topics)")
    p.add_argument("--n-top-words", type=int, default=8,
                   help="Cuantas palabras mostrar por topico (modo topics)")
    p.add_argument("--window", type=int, default=10,
                   help="(topics) Tamano de ventana deslizante para la coherencia UCI/PMI")
    p.add_argument("--no-scale", action="store_true",
                   help="(cluster) No escalar; util si quieres reproducir un ejercicio a mano")
    return p.parse_args()


# ----------------------------------------------------------------------------
# COHERENCIA UCI (basada en PMI) para evaluar la calidad de los topicos
# ----------------------------------------------------------------------------
def uci_coherence(palabras_topico, documentos, analyzer, window=10, epsilon=1e-4):
    """Coherencia UCI de UN topico = PMI medio de todos los pares de sus top palabras.

      C_UCI = (2 / (N*(N-1))) * sum_{i<j} PMI(wi, wj)
      PMI(wi, wj) = log( (P(wi,wj) + epsilon) / (P(wi) * P(wj)) )

    Las probabilidades se estiman contando en cuantas VENTANAS deslizantes
    (de tamano 'window') aparece cada palabra (P(wi)) y cada pareja (P(wi,wj)).
    Un valor mas alto = palabras que suelen aparecer juntas = topico mas coherente.
    """
    # Troceamos cada documento en ventanas y guardamos el conjunto de palabras de cada una.
    ventanas = []
    for doc in documentos:
        tokens = analyzer(doc)          # misma tokenizacion que uso el vectorizador
        if len(tokens) <= window:
            ventanas.append(set(tokens))
        else:
            for i in range(len(tokens) - window + 1):
                ventanas.append(set(tokens[i:i + window]))
    total = len(ventanas) if ventanas else 1

    # Frecuencia (en cuantas ventanas aparece) de cada palabra individual.
    cuenta = Counter()
    for v in ventanas:
        cuenta.update(v)

    def p(w):
        return cuenta[w] / total

    def p_junto(a, b):
        c = sum(1 for v in ventanas if a in v and b in v)
        return c / total

    pmis = []
    for wi, wj in combinations(palabras_topico, 2):
        pmi = math.log((p_junto(wi, wj) + epsilon) / (p(wi) * p(wj) + epsilon))
        pmis.append(pmi)

    return sum(pmis) / len(pmis) if pmis else 0.0


# ----------------------------------------------------------------------------
# MODO CLUSTER: K-means
# ----------------------------------------------------------------------------
def cluster(args):
    df = pd.read_csv(args.file)
    print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")

    # Nos quedamos solo con las columnas numericas (K-means trabaja con distancias).
    X = df.select_dtypes(include=["int64", "float64"])
    print(f"Columnas numericas usadas: {list(X.columns)}")

    # Escalar es recomendable para que ninguna columna domine por su rango.
    # Con --no-scale lo desactivas (p.ej. para reproducir un ejercicio de papel).
    if args.no_scale:
        X_use = X.values
        print("Escalado: NO (datos en bruto)")
    else:
        X_use = StandardScaler().fit_transform(X)
        print("Escalado: SI (StandardScaler)")

    # K-means: agrupa en --k grupos. n_init=10 -> prueba 10 inicializaciones y
    # se queda con la mejor (mitiga el problema de la mala inicializacion).
    km = KMeans(n_clusters=args.k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_use)

    print(f"\n=== K-means con k={args.k} ===")
    print("Tamano de cada cluster:")
    print(pd.Series(labels).value_counts().sort_index().to_string())

    # Centroides en la escala ORIGINAL (mas facil de interpretar).
    if args.no_scale:
        centros = km.cluster_centers_
    else:
        centros = StandardScaler().fit(X).inverse_transform(km.cluster_centers_)
    print("\nCentroides (valor medio de cada grupo):")
    print(pd.DataFrame(centros, columns=X.columns).round(2).to_string())

    # Silhouette: mide si los grupos estan bien separados. Va de -1 a 1
    # (cerca de 1 = grupos compactos y separados; cerca de 0 = solapados).
    if 2 <= args.k < len(X):
        sil = silhouette_score(X_use, labels)
        print(f"\nSilhouette score: {sil:.3f}  (cerca de 1 = grupos bien separados)")

    out = df.copy()
    out["cluster"] = labels
    out.to_csv(args.output, index=False)
    print(f"\nResultado guardado en: {args.output}")
    print(out.head(10).to_string())


# ----------------------------------------------------------------------------
# MODO TOPICS: LDA (Latent Dirichlet Allocation)
# ----------------------------------------------------------------------------
def topics(args):
    if not args.text_col:
        raise SystemExit("ERROR: en modo topics necesitas --text-col (columna con el texto).")

    df = pd.read_csv(args.file)
    if args.text_col not in df.columns:
        raise SystemExit(f"ERROR: no existe la columna '{args.text_col}'. Columnas: {list(df.columns)}")

    documentos = df[args.text_col].astype(str).tolist()
    print(f"Documentos cargados: {len(documentos)}")

    # CountVectorizer: convierte cada texto en un vector de frecuencias de palabras
    # (Bag of Words). LDA necesita CUENTAS de palabras, no TF-IDF.
    #   stop_words='english' -> quita 'the', 'and'... (palabras vacias).
    #   max_df=0.95 -> ignora palabras que salen en >95% de docs (demasiado comunes).
    #   min_df=1    -> la palabra debe salir al menos en 1 doc (sube a 2 si tienes muchos textos).
    vectorizer = CountVectorizer(stop_words="english", max_df=0.95, min_df=1)
    tf = vectorizer.fit_transform(documentos)
    feature_names = vectorizer.get_feature_names_out()
    print(f"Vocabulario: {len(feature_names)} palabras distintas")

    # LDA: descubre --k topicos. OJO: el numero de topicos lo decides TU,
    # LDA no lo adivina (eso es un parametro de entrada, como en el PDF).
    lda = LatentDirichletAllocation(n_components=args.k, max_iter=20,
                                    learning_method="online",
                                    learning_offset=50.0, random_state=RANDOM_STATE)
    W = lda.fit_transform(tf)   # W: para cada documento, cuanto pesa cada topico
    H = lda.components_          # H: para cada topico, cuanto pesa cada palabra

    # 1) Palabras mas representativas de cada topico (lo que da nombre al tema)
    #    + coherencia UCI/PMI de cada uno (mide si esas palabras "pegan" entre si).
    analyzer = vectorizer.build_analyzer()
    print(f"\n=== {args.k} topicos descubiertos (top {args.n_top_words} palabras) ===")
    coherencias = []
    for idx, topic in enumerate(H):
        top = topic.argsort()[: -args.n_top_words - 1 : -1]
        palabras = [feature_names[i] for i in top]
        coh = uci_coherence(palabras, documentos, analyzer, window=args.window)
        coherencias.append(coh)
        print(f"  Topico {idx}: {', '.join(palabras)}")
        print(f"           coherencia UCI (PMI medio, ventana={args.window}): {coh:.3f}")

    print(f"\nCoherencia UCI media del modelo: {np.mean(coherencias):.3f}  "
          f"(mas alta = topicos mas coherentes; sirve para comparar valores de --k)")

    # 2) A cada documento le asignamos su topico dominante (el de mayor peso en W).
    topico_dominante = W.argmax(axis=1)
    out = df.copy()
    out["topico"] = topico_dominante
    out.to_csv(args.output, index=False)

    print("\n=== Topico dominante por documento ===")
    for i, doc in enumerate(documentos):
        corto = (doc[:60] + "...") if len(doc) > 60 else doc
        print(f"  [Topico {topico_dominante[i]}] {corto}")
    print(f"\nResultado guardado en: {args.output}")


if __name__ == "__main__":
    np.random.seed(RANDOM_STATE)
    args = parse_args()
    if args.mode == "cluster":
        cluster(args)
    else:
        topics(args)
