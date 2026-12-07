"""
Convierte modelo_empaques.keras a modelo_empaques.tflite (para la VM gratuita sin TensorFlow)
y verifica que ambos den la misma clase. Ejecutar en Colab:
    !python scripts/convertir_tflite.py --modelos /content/drive/MyDrive/asistente_pt/modelos --imgs imagenes_prueba
"""
import argparse, glob, os, sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "api"))
from vision_lite import CLASES_ES, cargar_imagen  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--modelos", required=True)
ap.add_argument("--imgs", default="imagenes_prueba")
a = ap.parse_args()

modelo = tf.keras.models.load_model(os.path.join(a.modelos, "modelo_empaques.keras"))
# Modelo de inferencia: se quita el aumento de datos (solo actúa al entrenar) y el Dropout.
base = next(l for l in modelo.layers if l.name.startswith("efficientnet"))
entrada = tf.keras.Input((224, 224, 3))
x = base(entrada, training=False)
x = modelo.get_layer("promedio_global")(x)
salida = modelo.get_layer("clasificacion")(x)
inferencia = tf.keras.Model(entrada, salida)

conv = tf.lite.TFLiteConverter.from_keras_model(inferencia)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.target_spec.supported_types = [tf.float16]          # pesos en float16: ~8 MB
ruta = os.path.join(a.modelos, "modelo_empaques.tflite")
open(ruta, "wb").write(conv.convert())
print(f"Guardado: {ruta} ({os.path.getsize(ruta)/1e6:.1f} MB)")

interp = tf.lite.Interpreter(model_path=ruta); interp.allocate_tensors()
ie, oe = interp.get_input_details()[0], interp.get_output_details()[0]
iguales = total = 0
for f in sorted(glob.glob(os.path.join(a.imgs, "*.jpg"))):
    x = cargar_imagen(f)[None, ...]
    pk = modelo.predict(x, verbose=0)[0]
    interp.set_tensor(ie["index"], x.astype(ie["dtype"])); interp.invoke(); pl = interp.get_tensor(oe["index"])[0]
    ok = pk.argmax() == pl.argmax(); iguales += ok; total += 1
    print(f"{os.path.basename(f):<14} keras={CLASES_ES[pk.argmax()]} {pk.max():.3f} | tflite={CLASES_ES[pl.argmax()]} {pl.max():.3f} {'✔' if ok else '✘'}")
print(f"Coinciden {iguales}/{total}")
