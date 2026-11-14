"""Entrena y evalúa el clasificador de intenciones del Asistente PT.

Compara cuatro configuraciones (Bag of Words y TF-IDF con Naive Bayes y SVM),
elige la mejor por F1 macro en validación cruzada agrupada y la evalúa en un
conjunto de prueba que nunca vio, más una prueba de robustez escrita a mano.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from nlp_pt import analizador_palabras, normalizar, mostrar_pasos

SEMILLA = 42
SALIDA = Path("resultados_texto")
SALIDA.mkdir(exist_ok=True)


def tfidf_palabras():
    return TfidfVectorizer(analyzer=analizador_palabras, sublinear_tf=True)


def tfidf_caracteres():
    # Los n-gramas de caracteres ayudan con errores de escritura ("categria").
    return TfidfVectorizer(
        preprocessor=normalizar, analyzer="char_wb",
        ngram_range=(3, 5), sublinear_tf=True, min_df=2,
    )


def construir_modelos():
    """Las cuatro configuraciones que vamos a comparar."""
    return {
        "BoW + Naive Bayes": Pipeline([
            ("vector", CountVectorizer(analyzer=analizador_palabras)),
            ("modelo", MultinomialNB(alpha=0.5)),
        ]),
        "TF-IDF + Naive Bayes": Pipeline([
            ("vector", tfidf_palabras()),
            ("modelo", MultinomialNB(alpha=0.1)),
        ]),
        "TF-IDF + SVM lineal": Pipeline([
            ("vector", tfidf_palabras()),
            ("modelo", LinearSVC(C=1.0, class_weight="balanced", random_state=SEMILLA)),
        ]),
        "TF-IDF palabras+caracteres + SVM lineal": Pipeline([
            ("vector", FeatureUnion([
                ("palabras", tfidf_palabras()),
                ("caracteres", tfidf_caracteres()),
            ])),
            ("modelo", LinearSVC(C=1.0, class_weight="balanced", random_state=SEMILLA)),
        ]),
    }


def metricas(y_real, y_pred):
    return {
        "accuracy": accuracy_score(y_real, y_pred),
        "precision_macro": precision_score(y_real, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_real, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_real, y_pred, average="macro", zero_division=0),
    }


def graficar_matriz(y_real, y_pred, etiquetas, titulo, ruta):
    matriz = confusion_matrix(y_real, y_pred, labels=etiquetas)
    plt.figure(figsize=(11, 9))
    sns.heatmap(matriz, annot=True, fmt="d", cmap="Greens",
                xticklabels=etiquetas, yticklabels=etiquetas, cbar=False)
    plt.title(titulo)
    plt.xlabel("Intención predicha")
    plt.ylabel("Intención real")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(ruta, dpi=160)
    plt.close()


def main():
    datos = pd.read_csv("dataset_intenciones.csv")
    robustez = pd.read_csv("prueba_robustez.csv")
    etiquetas = sorted(datos["intencion"].unique())

    # Separamos 20 % de los grupos para prueba final. Al agrupar, una frase y
    # sus variantes (sin acento, con error) nunca quedan en lados distintos.
    divisor = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    idx_train, idx_test = next(divisor.split(datos["texto"], datos["intencion"], datos["grupo"]))
    entrenamiento, prueba = datos.iloc[idx_train], datos.iloc[idx_test]

    # 1) Validación cruzada agrupada de 5 folds sobre entrenamiento.
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    resumen_cv = []
    for nombre, modelo in construir_modelos().items():
        puntajes = cross_validate(
            modelo, entrenamiento["texto"], entrenamiento["intencion"],
            groups=entrenamiento["grupo"], cv=cv,
            scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
        )
        resumen_cv.append({
            "modelo": nombre,
            **{f"cv_{m}": float(np.mean(puntajes[f"test_{m}"]))
               for m in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]},
            "cv_f1_macro_desv": float(np.std(puntajes["test_f1_macro"])),
        })
    tabla_cv = pd.DataFrame(resumen_cv).sort_values("cv_f1_macro", ascending=False)
    tabla_cv.to_csv(SALIDA / "comparacion_modelos_cv.csv", index=False)
    print(tabla_cv.round(3).to_string(index=False))

    # 2) Entrenamos todos en el 80 % y medimos en la prueba y en la robustez.
    filas_prueba, predicciones = [], {}
    for nombre, modelo in construir_modelos().items():
        modelo.fit(entrenamiento["texto"], entrenamiento["intencion"])
        pred_p = modelo.predict(prueba["texto"])
        pred_r = modelo.predict(robustez["texto"])
        predicciones[nombre] = (modelo, pred_p, pred_r)
        filas_prueba.append({"modelo": nombre,
                             **{f"prueba_{k}": v for k, v in metricas(prueba["intencion"], pred_p).items()},
                             **{f"robustez_{k}": v for k, v in metricas(robustez["intencion"], pred_r).items()}})
    tabla_prueba = pd.DataFrame(filas_prueba)
    tabla_prueba.to_csv(SALIDA / "comparacion_modelos_prueba.csv", index=False)

    # 3) El ganador se decide por F1 macro en validación cruzada.
    ganador = tabla_cv.iloc[0]["modelo"]
    modelo, pred_p, pred_r = predicciones[ganador]
    reporte = classification_report(prueba["intencion"], pred_p, output_dict=True, zero_division=0)
    pd.DataFrame(reporte).T.to_csv(SALIDA / "reporte_por_intencion.csv")
    graficar_matriz(prueba["intencion"], pred_p, etiquetas,
                    f"Matriz de confusión - {ganador} (prueba)", SALIDA / "matriz_confusion_texto.png")
    graficar_matriz(robustez["intencion"], pred_r, etiquetas,
                    f"Matriz de confusión - {ganador} (robustez)", SALIDA / "matriz_confusion_robustez.png")

    # 4) Gráfica comparativa de los cuatro modelos.
    largo = tabla_cv.melt(id_vars="modelo", value_vars=["cv_accuracy", "cv_precision_macro", "cv_recall_macro", "cv_f1_macro"],
                          var_name="metrica", value_name="valor")
    largo["metrica"] = largo["metrica"].str.replace("cv_", "")
    plt.figure(figsize=(11, 5))
    sns.barplot(data=largo, x="metrica", y="valor", hue="modelo", palette="Greens_d")
    plt.ylim(0.5, 1.0)
    plt.title("Comparación de modelos de intenciones (validación cruzada agrupada, 5 folds)")
    plt.ylabel("Valor promedio")
    plt.xlabel("")
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(SALIDA / "comparacion_modelos_texto.png", dpi=160)
    plt.close()

    # 5) Errores de robustez para analizarlos uno por uno.
    errores = robustez.assign(prediccion=pred_r)
    errores = errores[errores["intencion"] != errores["prediccion"]]
    errores.to_csv(SALIDA / "errores_robustez.csv", index=False)
    por_tipo = robustez.assign(acierto=(robustez["intencion"] == pred_r)).groupby("tipo_variacion")["acierto"].agg(["mean", "count"])
    por_tipo.to_csv(SALIDA / "robustez_por_tipo.csv")

    # 6) Modelo final con probabilidades calibradas para poder abstenerse.
    final = construir_modelos()[ganador]
    final.set_params(modelo=CalibratedClassifierCV(final.named_steps["modelo"], cv=5)) \
        if isinstance(final.named_steps["modelo"], LinearSVC) else None
    final.fit(datos["texto"], datos["intencion"])
    joblib.dump(final, SALIDA / "modelo_intenciones.joblib")

    pasos = mostrar_pasos("¿Cómo puedo clasificar una bebida energética nueva?")
    vocab = final.named_steps["vector"]
    with open(SALIDA / "resumen_texto.json", "w", encoding="utf-8") as f:
        json.dump({
            "frases_totales": len(datos), "grupos": int(datos["grupo"].nunique()),
            "intenciones": etiquetas, "entrenamiento": len(entrenamiento), "prueba": len(prueba),
            "robustez": len(robustez), "ganador": ganador,
            "metricas_prueba": metricas(prueba["intencion"], pred_p),
            "metricas_robustez": metricas(robustez["intencion"], pred_r),
            "ejemplo_pipeline": pasos,
        }, f, ensure_ascii=False, indent=2)
    print("\nGanador:", ganador)
    print(pd.DataFrame(filas_prueba).round(3).to_string(index=False))
    print(errores.to_string(index=False))
    print(por_tipo)


if __name__ == "__main__":
    main()
