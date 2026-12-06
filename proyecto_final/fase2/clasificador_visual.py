"""Clasificador visual de empaques para el Asistente PT.

Clases: botella, lata, caja y bolsa.
Datos: Open Images V7 (Google), recortando los cuadros anotados de cada objeto.
Modelo: EfficientNetB0 preentrenado en ImageNet con transferencia de
aprendizaje en dos fases (cabeza nueva y después ajuste fino de las últimas
capas).

Pensado para ejecutarse en Google Colab con GPU.
"""

import json
import random
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split

SEMILLA = 42
TAMANO = 224
CLASES_ES = ["botella", "lata", "caja", "bolsa"]
# Nombre de cada clase en Open Images (lista de 600 clases con cuadros).
# Si un nombre cambia entre versiones, se prueba el siguiente de la lista.
CLASES_OPEN_IMAGES = {"botella": ["Bottle"], "lata": ["Tin can"],
                      "caja": ["Box", "Carton"], "bolsa": ["Plastic bag"]}

URL_CLASES = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
URL_CUADROS = {
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
URL_IMAGEN = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"


def fijar_semillas():
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    import tensorflow as tf
    tf.random.set_seed(SEMILLA)


# ------------------------------------------------------------------
# 1. Construcción del conjunto de imágenes
# ------------------------------------------------------------------
def seleccionar_cuadros(max_por_clase=300):
    """Elige un objeto por imagen para cada clase, sin ambigüedades."""
    clases = pd.read_csv(URL_CLASES, header=None, names=["LabelName", "DisplayName"])
    mapa = {}
    for clase_es, nombres in CLASES_OPEN_IMAGES.items():
        fila = clases[clases["DisplayName"].isin(nombres)]
        if fila.empty:
            raise ValueError(f"No encontré ninguna de {nombres} en Open Images.")
        print(f"{clase_es:>8} <- {fila.iloc[0]['DisplayName']} ({fila.iloc[0]['LabelName']})")
        mapa[fila.iloc[0]["LabelName"]] = clase_es

    partes = []
    for split, url in URL_CUADROS.items():
        cuadros = pd.read_csv(url, usecols=["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax",
                                            "IsGroupOf", "IsDepiction", "IsTruncated", "IsOccluded"])
        cuadros = cuadros[cuadros["LabelName"].isin(mapa)].copy()
        cuadros["split_origen"] = split
        partes.append(cuadros)
    cuadros = pd.concat(partes)
    cuadros["clase"] = cuadros["LabelName"].map(mapa)
    cuadros["area"] = (cuadros["XMax"] - cuadros["XMin"]) * (cuadros["YMax"] - cuadros["YMin"])

    # Quitamos imágenes que tienen más de una de nuestras clases (serían ambiguas),
    # grupos de objetos, dibujos y objetos demasiado pequeños o muy tapados.
    clases_por_imagen = cuadros.groupby("ImageID")["clase"].nunique()
    cuadros = cuadros[cuadros["ImageID"].isin(clases_por_imagen[clases_por_imagen == 1].index)]
    cuadros = cuadros[(cuadros["IsGroupOf"] == 0) & (cuadros["IsDepiction"] == 0)
                      & (cuadros["area"] >= 0.02) & (cuadros["IsOccluded"] != 1)]
    # Un solo objeto por imagen (el más grande) para no repetir la misma foto.
    cuadros = cuadros.sort_values("area", ascending=False).drop_duplicates("ImageID")

    seleccion = []
    for clase in CLASES_ES:
        grupo = cuadros[cuadros["clase"] == clase]
        seleccion.append(grupo.sample(n=min(max_por_clase, len(grupo)), random_state=SEMILLA))
    seleccion = pd.concat(seleccion).reset_index(drop=True)
    print("Objetos disponibles por clase tras filtrar:")
    print(cuadros["clase"].value_counts().reindex(CLASES_ES))
    return seleccion


def _descargar_recorte(fila, carpeta):
    """Descarga la imagen, recorta el objeto con 10 % de margen y la guarda."""
    destino = carpeta / fila.clase / f"{fila.ImageID}.jpg"
    if destino.exists():
        return str(destino)
    try:
        respuesta = requests.get(URL_IMAGEN.format(split=fila.split_origen, id=fila.ImageID), timeout=20)
        respuesta.raise_for_status()
        imagen = Image.open(BytesIO(respuesta.content)).convert("RGB")
        ancho, alto = imagen.size
        margen_x = 0.1 * (fila.XMax - fila.XMin)
        margen_y = 0.1 * (fila.YMax - fila.YMin)
        caja = (max(0, (fila.XMin - margen_x) * ancho), max(0, (fila.YMin - margen_y) * alto),
                min(ancho, (fila.XMax + margen_x) * ancho), min(alto, (fila.YMax + margen_y) * alto))
        recorte = imagen.crop(caja)
        if min(recorte.size) < 48:
            return None
        recorte.thumbnail((400, 400))
        destino.parent.mkdir(parents=True, exist_ok=True)
        recorte.save(destino, quality=92)
        return str(destino)
    except Exception:
        return None


def construir_dataset(carpeta="imagenes_empaques", max_por_clase=300):
    """Descarga los recortes y regresa un DataFrame con ruta y clase."""
    carpeta = Path(carpeta)
    seleccion = seleccionar_cuadros(max_por_clase)
    with ThreadPoolExecutor(max_workers=16) as ejecutor:
        rutas = list(ejecutor.map(lambda f: _descargar_recorte(f, carpeta), seleccion.itertuples()))
    seleccion["ruta"] = rutas
    datos = seleccion.dropna(subset=["ruta"])[["ImageID", "clase", "ruta"]].reset_index(drop=True)
    datos.to_csv("dataset_imagenes.csv", index=False)
    print("Imágenes descargadas por clase:")
    print(datos["clase"].value_counts().reindex(CLASES_ES))
    return datos


def dividir(datos):
    """70 % entrenamiento, 15 % validación y 15 % prueba, estratificado."""
    entrenamiento, resto = train_test_split(datos, test_size=0.30, stratify=datos["clase"], random_state=SEMILLA)
    validacion, prueba = train_test_split(resto, test_size=0.50, stratify=resto["clase"], random_state=SEMILLA)
    return entrenamiento, validacion, prueba


# ------------------------------------------------------------------
# 2. Modelo con transferencia de aprendizaje
# ------------------------------------------------------------------
def cargar_imagen(ruta):
    imagen = Image.open(ruta).convert("RGB").resize((TAMANO, TAMANO))
    return np.asarray(imagen, dtype="float32")  # EfficientNet escala internamente 0-255


def a_tf(datos, lote=32, mezclar=False):
    import tensorflow as tf
    x = np.stack([cargar_imagen(r) for r in datos["ruta"]])
    y = np.array([CLASES_ES.index(c) for c in datos["clase"]])
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if mezclar:
        ds = ds.shuffle(len(x), seed=SEMILLA)
    return ds.batch(lote).prefetch(tf.data.AUTOTUNE)


def construir_modelo(pesos="imagenet"):
    """EfficientNetB0 congelado + aumento de datos + cabeza de 4 clases."""
    import tensorflow as tf
    from tensorflow.keras import layers
    aumento = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
    ], name="aumento_datos")
    base = tf.keras.applications.EfficientNetB0(include_top=False, weights=pesos,
                                                input_shape=(TAMANO, TAMANO, 3))
    base.trainable = False
    entradas = layers.Input(shape=(TAMANO, TAMANO, 3))
    x = aumento(entradas)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="promedio_global")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    salidas = layers.Dense(len(CLASES_ES), activation="softmax", name="clasificacion")(x)
    modelo = tf.keras.Model(entradas, salidas, name="efficientnetb0_empaques")
    return modelo, base


def entrenar(modelo, base, ds_train, ds_val, pesos_clase, epocas_1=12, epocas_2=8):
    """Fase 1: solo la cabeza. Fase 2: ajuste fino de las últimas 30 capas."""
    import tensorflow as tf
    paro = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = modelo.fit(ds_train, validation_data=ds_val, epochs=epocas_1,
                    class_weight=pesos_clase, callbacks=[paro], verbose=2)

    base.trainable = True
    for capa in base.layers[:-30]:
        capa.trainable = False
    for capa in base.layers:  # BatchNormalization se queda congelada
        if isinstance(capa, tf.keras.layers.BatchNormalization):
            capa.trainable = False
    modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = modelo.fit(ds_train, validation_data=ds_val, epochs=epocas_2,
                    class_weight=pesos_clase, callbacks=[paro], verbose=2)
    historia = {k: h1.history[k] + h2.history.get(k, []) for k in h1.history}
    historia["fin_fase_1"] = len(h1.history["loss"])
    return historia


# ------------------------------------------------------------------
# 3. Evaluación
# ------------------------------------------------------------------
def evaluar(modelo, prueba, historia, carpeta="resultados_vision"):
    carpeta = Path(carpeta)
    carpeta.mkdir(exist_ok=True)
    x = np.stack([cargar_imagen(r) for r in prueba["ruta"]])
    y = np.array([CLASES_ES.index(c) for c in prueba["clase"]])
    probabilidades = modelo.predict(x, verbose=0)
    pred = probabilidades.argmax(axis=1)

    resultados = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "por_clase": classification_report(y, pred, target_names=CLASES_ES, output_dict=True, zero_division=0),
        "matriz_confusion": confusion_matrix(y, pred).tolist(),
        "imagenes_prueba": int(len(y)),
    }
    print(classification_report(y, pred, target_names=CLASES_ES, zero_division=0))

    plt.figure(figsize=(6, 5))
    sns.heatmap(np.array(resultados["matriz_confusion"]), annot=True, fmt="d", cmap="Greens",
                xticklabels=CLASES_ES, yticklabels=CLASES_ES, cbar=False)
    plt.title("Matriz de confusión - EfficientNetB0 (prueba)")
    plt.xlabel("Empaque predicho"); plt.ylabel("Empaque real")
    plt.tight_layout(); plt.savefig(carpeta / "matriz_confusion_vision.png", dpi=160); plt.show()

    fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
    for eje, metrica, titulo in [(ejes[0], "accuracy", "Accuracy"), (ejes[1], "loss", "Pérdida")]:
        eje.plot(historia[metrica], label="Entrenamiento")
        eje.plot(historia[f"val_{metrica}"], label="Validación")
        eje.axvline(historia["fin_fase_1"] - 0.5, linestyle="--", color="gray", label="Inicio ajuste fino")
        eje.set_title(f"{titulo} por época"); eje.set_xlabel("Época"); eje.legend(); eje.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(carpeta / "curvas_aprendizaje_vision.png", dpi=160); plt.show()

    errores = np.where(pred != y)[0][:8]
    if len(errores):
        plt.figure(figsize=(14, 4))
        for i, idx in enumerate(errores):
            plt.subplot(1, len(errores), i + 1)
            plt.imshow(x[idx].astype("uint8"))
            plt.title(f"Real: {CLASES_ES[y[idx]]}\nPred: {CLASES_ES[pred[idx]]}\n{probabilidades[idx].max():.0%}", fontsize=9)
            plt.axis("off")
        plt.tight_layout(); plt.savefig(carpeta / "errores_vision.png", dpi=160); plt.show()

    with open(carpeta / "resultados_visuales.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    return resultados


def crear_clasificador(modelo):
    """Regresa la función que usa el asistente: ruta -> (clase, confianza)."""
    def clasificar(ruta):
        probabilidades = modelo.predict(cargar_imagen(ruta)[None, ...], verbose=0)[0]
        return CLASES_ES[int(probabilidades.argmax())], float(probabilidades.max())
    return clasificar
