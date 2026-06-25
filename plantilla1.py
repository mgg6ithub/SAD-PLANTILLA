# -*- coding: utf-8 -*-
"""
Plantilla de clasificacion para examen practico (Sistemas de Ayuda a la Decision).

Idea: un Pipeline de sklearn que junta PREPROCESADO + MODELO en un solo objeto.
Asi, al guardarlo con pickle, conservamos tambien el preprocesado y en prediccion
no tenemos que repetir nada: el .pkl ya sabe escalar, imputar y codificar.

Uso tipico:
  Entrenar:
    python plantilla.py --mode train --file irisOverSampled.csv --target Especie --algorithm knn --model modelo.pkl

  Entrenar con barrido de hiperparametros:
    python plantilla.py --mode train --file irisOverSampled.csv --target Especie --algorithm random_forest --gridsearch --model modelo.pkl

  Predecir instancias nuevas (CSV sin la columna clase):
    python plantilla.py --mode predict --file irisTest.csv --model modelo.pkl --output predicciones.csv
"""

import argparse
import pickle

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import confusion_matrix, classification_report

RANDOM_STATE = 42

# ----------------------------------------------------------------------------
# 1. Argumentos de linea de comandos
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Clasificador para examen practico.")
    p.add_argument("--mode", choices=["train", "predict"],
                   help="train = entrenar y guardar modelo; predict = predecir CSV nuevo")
    p.add_argument("--explore", "-e", action="store_true",
                   help="Solo inspecciona el CSV (filas, columnas, tipos, nulos, outliers) y termina")
    p.add_argument("--file", required=True, help="Ruta del CSV de entrada")
    p.add_argument("--target", help="Nombre de la columna clase (solo en train)")
    p.add_argument("--algorithm", default="random_forest",
                   choices=["knn", "decision_tree", "random_forest",
                            "gaussian_nb", "logistic_regression"],
                   help="Algoritmo a entrenar")
    p.add_argument("--model", default="modelo.pkl", help="Ruta del .pkl del modelo")
    p.add_argument("--output", default="predicciones.csv",
                   help="CSV de salida con las predicciones (solo en predict)")
    p.add_argument("--gridsearch", action="store_true",
                   help="Si se indica, busca hiperparametros con GridSearchCV (scoring=f1_macro)")
    p.add_argument("--test-size", type=float, default=0.25,
                   help="Proporcion para el conjunto de test en train")
    p.add_argument("--impute", default="mean", choices=["mean", "median"],
                   help="Como rellenar nulos numericos: mean (media, por defecto) o "
                        "median (mediana, mejor si hay outliers)")
    return p.parse_args()


# ----------------------------------------------------------------------------
# 2. Preprocesado: detectar tipos y montar el transformador de columnas
# ----------------------------------------------------------------------------
def build_preprocessor(X, num_strategy="mean"):
    """Construye un ColumnTransformer que trata por separado columnas numericas y categoricas.
    Numericas:   imputar (media o mediana, segun num_strategy) + escalar (StandardScaler).
    Categoricas: imputar la moda + One-Hot (una columna 0/1 por categoria).
    """
    # Detectamos automaticamente que columnas son numericas y cuales categoricas
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "bool", "category"]).columns.tolist()

    print(f"  Columnas numericas ({len(num_cols)}): {num_cols}")
    print(f"  Columnas categoricas ({len(cat_cols)}): {cat_cols}")
    print(f"  Imputacion de nulos numericos: {num_strategy}")

    # KNN/logistica se basan en distancias/escala -> por eso escalamos las numericas.
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy=num_strategy)),
        ("scaler", StandardScaler()),
    ])
    # OneHot convierte categorias en numeros sin inventar un orden falso.
    # handle_unknown='ignore' evita que reviente si en prediccion aparece una categoria nueva.
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ])


# ----------------------------------------------------------------------------
# 3. Modelos y sus rejillas de hiperparametros para GridSearchCV
# ----------------------------------------------------------------------------
def get_model_and_grid(algorithm):
    """Devuelve (modelo_base, grid_de_hiperparametros).
    Los nombres del grid llevan el prefijo 'model__' porque el modelo va dentro del Pipeline.
    """
    if algorithm == "knn":
        # weights: 'uniform' todos votan igual; 'distance' los cercanos pesan mas.
        # p=1 Manhattan, p=2 Euclidea.
        model = KNeighborsClassifier()
        grid = {"model__n_neighbors": [3, 5, 7],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2]}

    elif algorithm == "decision_tree":
        model = DecisionTreeClassifier(random_state=RANDOM_STATE)
        grid = {"model__criterion": ["gini", "entropy"],
                "model__max_depth": [None, 5, 10],
                "model__min_samples_leaf": [1, 2, 5]}

    elif algorithm == "random_forest":
        model = RandomForestClassifier(random_state=RANDOM_STATE)
        grid = {"model__n_estimators": [100, 200],
                "model__max_depth": [None, 10]}

    elif algorithm == "gaussian_nb":
        # Util para atributos numericos continuos (asume distribucion normal).
        model = GaussianNB()
        grid = {}  # no tiene hiperparametros relevantes que barrer

    elif algorithm == "logistic_regression":
        model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        grid = {"model__C": [0.1, 1.0, 10.0]}

    else:
        raise ValueError(f"Algoritmo no soportado: {algorithm}")

    return model, grid


# ----------------------------------------------------------------------------
# 4. Modo TRAIN
# ----------------------------------------------------------------------------
def train(args):
    df = pd.read_csv(args.file)
    print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")

    # Comprobamos que la columna objetivo existe
    if args.target not in df.columns:
        raise SystemExit(f"ERROR: la columna '{args.target}' no esta. Columnas: {list(df.columns)}")

    # Separamos X e y: X son los atributos y, y es la clase que queremos predecir.
    X = df.drop(columns=[args.target])
    y = df[args.target]

    print("\nDistribucion de clases (mira si esta desbalanceado):")
    print(y.value_counts())

    # Preprocesado (aprende solo con train gracias al Pipeline) + modelo, todo en un objeto.
    preprocessor = build_preprocessor(X, num_strategy=args.impute)
    model, grid = get_model_and_grid(args.algorithm)
    pipe = Pipeline([("prep", preprocessor), ("model", model)])

    # Si test_size es 0 (o casi), NO apartamos test: entrenamos con TODO el CSV.
    # Util cuando solo quieres generar el .pkl y luego predecir sobre otro CSV aparte.
    sin_test = args.test_size <= 0

    if sin_test:
        X_train, y_train = X, y
        X_test, y_test = None, None
        print(f"\nReparto del CSV ({len(X)} filas en total):")
        print(f"  -> ENTRENAR (train): {len(X_train)} filas (TODAS; sin test interno)")
        print("  -> EVALUAR  (test) : 0 filas (test-size=0, no hay evaluacion interna)")
    else:
        # train/test split: stratify mantiene la proporcion de clases en ambos lados.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=RANDOM_STATE, stratify=y)
        print(f"\nReparto del CSV ({len(X)} filas en total):")
        print(f"  -> ENTRENAR (train): {len(X_train)} filas")
        print(f"  -> EVALUAR  (test) : {len(X_test)} filas  (el modelo NO las ve al entrenar; "
              f"el classification report de abajo es sobre ESTAS)")

    if args.gridsearch and grid:
        # f1_macro: trata todas las clases por igual (bueno con desbalanceo).
        print("\nLanzando GridSearchCV (scoring=f1_macro)...")
        gs = GridSearchCV(pipe, grid, cv=5, scoring="f1_macro", n_jobs=-1)
        gs.fit(X_train, y_train)
        print("Mejores parametros:", gs.best_params_)
        print("Mejor f1_macro (cv):", round(gs.best_score_, 4))
        best = gs.best_estimator_
    else:
        # fit = el modelo aprende de X_train, y_train (incluido el preprocesado).
        pipe.fit(X_train, y_train)
        best = pipe

    # Evaluamos sobre el test (datos que el modelo no vio al entrenar).
    if not sin_test:
        y_pred = best.predict(X_test)
        print("\n=== Matriz de confusion (filas=real, columnas=predicho) ===")
        print(confusion_matrix(y_test, y_pred))
        print("\n=== Classification report ===")
        print(classification_report(y_test, y_pred))

    # Guardamos el pipeline ENTERO: asi el .pkl conserva tambien el preprocesado.
    with open(args.model, "wb") as f:
        pickle.dump(best, f)
    print(f"Modelo guardado en: {args.model}")


# ----------------------------------------------------------------------------
# 5. Modo PREDICT
# ----------------------------------------------------------------------------
def predict(args):
    df = pd.read_csv(args.file)
    print(f"Instancias a predecir: {df.shape[0]} filas")

    # Cargamos el pipeline guardado (ya trae preprocesado + modelo entrenado).
    with open(args.model, "rb") as f:
        model = pickle.load(f)

    # predict aplica el mismo preprocesado aprendido en train y devuelve la clase.
    preds = model.predict(df)

    out = df.copy()
    out["predicted_value"] = preds
    out.to_csv(args.output, index=False)
    print(f"Predicciones guardadas en: {args.output}")
    print(out.head())

    # Si el CSV nuevo TAMBIEN trae la clase real, comparamos real vs predicho y
    # sacamos metricas. Para auto-evaluarte/comparar modelos.
    # Buscamos la columna real: si pasaste --target la usamos; si no, intentamos
    # detectarla sola (una columna cuyos valores coincidan con las clases que el
    # modelo aprendio en el entrenamiento -> model.classes_).
    target_col = None
    if args.target and args.target in df.columns:
        target_col = args.target
    else:
        clases_modelo = set(model.classes_)
        for col in df.columns:
            if set(df[col].dropna().unique()).issubset(clases_modelo):
                target_col = col
                break

    if target_col:
        y_true = df[target_col]
        print(f"\nEl CSV trae la clase real ('{target_col}'). Evaluando prediccion:")
        print("\n=== Matriz de confusion (filas=real, columnas=predicho) ===")
        print(confusion_matrix(y_true, preds))
        print("\n=== Classification report ===")
        print(classification_report(y_true, preds))


# ----------------------------------------------------------------------------
# 5.b Modo EXPLORE: radiografia del CSV antes de entrenar/predecir
# ----------------------------------------------------------------------------
def explore(args):
    df = pd.read_csv(args.file)
    n_filas, n_cols = df.shape

    print("=" * 70)
    print(f"INSPECCION DE: {args.file}")
    print("=" * 70)
    print(f"Filas: {n_filas}   |   Columnas: {n_cols}")
    print(f"Filas duplicadas (exactas): {df.duplicated().sum()}")

    # --- Recorremos columna por columna ---
    print()
    print(f"{'Columna':<22} {'Tipo':<12} {'Nulos':>10} {'Distintos':>10}")
    print("-" * 56)
    num_cols, cat_cols = [], []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            tipo = "numerica"
            num_cols.append(col)
        else:
            tipo = "categorica"
            cat_cols.append(col)
        nulos = df[col].isnull().sum()
        pct = f"{nulos} ({nulos / n_filas:.0%})"
        print(f"{col:<22} {tipo:<12} {pct:>10} {df[col].nunique():>10}")

    # --- Nulos en total ---
    total_nulos = int(df.isnull().sum().sum())
    print(f"\n--- Nulos: {total_nulos} celdas vacias en total ---")
    if total_nulos:
        print("Consejo: pocos -> borrar filas (dropna); muchos -> imputar")
        print("         (media si es simetrica, mediana si hay outliers, moda si es categorica).")

    # --- Outliers en columnas numericas (regla del rango intercuartilico, IQR) ---
    print("\n--- Outliers (valores atipicos) por columna numerica ---")
    print("Regla IQR: se considera atipico lo que cae fuera de [Q1-1.5*IQR, Q3+1.5*IQR]")
    hay_outliers = False
    for col in num_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[col] < low) | (df[col] > high)
        n_out = int(mask.sum())
        if n_out:
            hay_outliers = True
        marca = "  <-- revisar" if n_out else ""
        print(f"  {col:<22} {n_out:>3} outliers   (min={df[col].min()}, max={df[col].max()}){marca}")

    if hay_outliers:
        print("\n>> Se han detectado valores atipicos (outliers). Te recomiendo imputar con")
        print("   la MEDIANA en vez de la media: anade  --impute median  al entrenar.")

    # --- Intento de adivinar la columna clase ---
    # Heuristica: una categorica con pocas categorias distintas (2 a 20).
    print("\n--- Posible columna clase (target) ---")
    candidatas = [c for c in cat_cols if 2 <= df[c].nunique() <= 20]
    if candidatas:
        print(f"Candidatas (categoricas con pocas clases): {candidatas}")
        for c in candidatas:
            print(f"\n  Distribucion de '{c}' (mira si esta desbalanceado):")
            print(df[c].value_counts().to_string().replace("\n", "\n    "))
    else:
        print("No esta claro. Mira tu las columnas y decide cual es la clase.")

    print("\n" + "=" * 70)


# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(RANDOM_STATE)
    args = parse_args()
    if args.explore:
        explore(args)
    elif args.mode == "train":
        if not args.target:
            raise SystemExit("ERROR: en modo train necesitas --target (columna clase).")
        train(args)
    elif args.mode == "predict":
        predict(args)
    else:
        raise SystemExit("ERROR: indica --mode train, --mode predict, o --explore.")
