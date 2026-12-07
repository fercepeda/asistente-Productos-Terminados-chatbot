"""
Clasificador visual ligero (TFLite) para servidores con poca memoria.

Carga fase2/modelos/modelo_empaques.tflite con LiteRT (ai-edge-litert) o tflite-runtime,
sin instalar TensorFlow completo (~1.5 GB menos de RAM y disco). Usa EXACTAMENTE el mismo
preprocesamiento que clasificador_visual.cargar_imagen(): RGB, 224 x 224, float32 en 0-255
(EfficientNetB0 escala internamente), y regresa (clase, confianza) igual que crear_clasificador().
"""
import threading

import numpy as np
from PIL import Image

TAMANO = 224
CLASES_ES = ["botella", "lata", "caja", "bolsa"]   # mismo orden que en el entrenamiento


def _interprete(ruta_modelo, hilos=2):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tflite_runtime.interpreter import Interpreter
    interprete = Interpreter(model_path=ruta_modelo, num_threads=hilos)
    interprete.allocate_tensors()
    return interprete


def cargar_imagen(ruta):
    imagen = Image.open(ruta).convert("RGB").resize((TAMANO, TAMANO))
    return np.asarray(imagen, dtype="float32")


def crear_clasificador_lite(ruta_modelo, hilos=2):
    """Regresa la función ruta -> (clase, confianza), segura para varios hilos."""
    interprete = _interprete(ruta_modelo, hilos)
    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]
    candado = threading.Lock()

    def clasificar(ruta):
        x = cargar_imagen(ruta)[None, ...].astype(entrada["dtype"])
        with candado:                      # un intérprete TFLite no es thread-safe
            interprete.set_tensor(entrada["index"], x)
            interprete.invoke()
            p = interprete.get_tensor(salida["index"])[0]
        return CLASES_ES[int(p.argmax())], float(p.max())

    return clasificar
