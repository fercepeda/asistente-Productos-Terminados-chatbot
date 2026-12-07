"""
Carga de los servicios de inferencia (sin reentrenar nada).

Espera esta estructura:
  fase2/
    nlp_pt.py, asistente_pt.py, clasificador_visual.py      <- código Fase 2
    modelos/modelo_intenciones.joblib                         <- SVM calibrado
    modelos/modelo_empaques.keras   (Colab, TensorFlow)       <- EfficientNetB0 entrenado
    modelos/modelo_empaques.tflite  (VM ligera, LiteRT)       <- mismo modelo convertido
    modelos/resultados_visuales.json, metricas_texto.json     <- métricas (opcional)

Visión: si existe el .tflite se usa LiteRT (no necesita TensorFlow); si no, el .keras con TensorFlow.
OCR: variable OCR_MOTOR = auto | easyocr | tesseract | ninguno.
Si visión u OCR fallan, la API sigue en modo DEGRADADO.
"""
import json
import logging
import os
import sys
import time

log = logging.getLogger("asistente_pt.servicios")

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_FASE2 = os.getenv("DIR_FASE2", os.path.join(RAIZ, "fase2"))
DIR_MODELOS = os.getenv("DIR_MODELOS", os.path.join(DIR_FASE2, "modelos"))
OCR_MOTOR = os.getenv("OCR_MOTOR", "auto")
sys.path.insert(0, DIR_FASE2)
sys.path.insert(0, RAIZ)


class Servicios:
    def __init__(self):
        self.chatbot = None
        self.vision = None
        self.motor_vision = None
        self.ocr = None
        self.motor_ocr = None
        self.agente = None
        self.errores_carga: dict[str, str] = {}
        self.tiempos_carga: dict[str, float] = {}

    @property
    def estado(self) -> str:
        if self.chatbot and self.vision:
            return "ok"
        return "degradado" if self.chatbot else "caido"

    def _cargar_vision(self):
        ruta_lite = os.path.join(DIR_MODELOS, "modelo_empaques.tflite")
        if os.path.exists(ruta_lite):
            from api.vision_lite import crear_clasificador_lite
            self.vision, self.motor_vision = crear_clasificador_lite(ruta_lite), "tflite"
            return
        import tensorflow as tf
        import clasificador_visual as cv
        modelo = tf.keras.models.load_model(os.path.join(DIR_MODELOS, "modelo_empaques.keras"))
        self.vision, self.motor_vision = cv.crear_clasificador(modelo), "keras"

    def cargar(self):
        from agente.agente_pt import AgentePT, EMPAQUE_COMPATIBLE_DEFAULT

        os.makedirs(os.path.join(RAIZ, "logs"), exist_ok=True)
        t = time.perf_counter()
        try:
            from asistente_pt import AsistentePT
            self.chatbot = AsistentePT(os.path.join(DIR_MODELOS, "modelo_intenciones.joblib"),
                                       ruta_registro=os.path.join(RAIZ, "logs", "registro_consultas.json"))
            self.tiempos_carga["chatbot"] = round(time.perf_counter() - t, 2)
        except Exception as e:  # noqa: BLE001
            self.errores_carga["chatbot"] = repr(e)
            log.exception("No se pudo cargar el chatbot")

        t = time.perf_counter()
        try:
            self._cargar_vision()
            self.tiempos_carga[f"vision_{self.motor_vision}"] = round(time.perf_counter() - t, 2)
        except Exception as e:  # noqa: BLE001
            self.errores_carga["vision"] = repr(e)
            log.exception("No se pudo cargar el clasificador visual (modo degradado)")

        if OCR_MOTOR != "ninguno":
            t = time.perf_counter()
            from agente.ocr_pt import crear_lector
            self.ocr, self.motor_ocr = crear_lector(OCR_MOTOR)
            if self.ocr:
                self.tiempos_carga[f"ocr_{self.motor_ocr}"] = round(time.perf_counter() - t, 2)
            else:
                self.errores_carga["ocr"] = "Sin motor OCR instalado (EasyOCR/Tesseract); se trabaja sin leer etiquetas."

        if self.chatbot:
            try:
                from asistente_pt import EMPAQUE_COMPATIBLE as compat
            except ImportError:
                compat = EMPAQUE_COMPATIBLE_DEFAULT
            self.agente = AgentePT(self.chatbot, self.vision, empaque_compatible=compat,
                                   lector_etiqueta=self.ocr)
        return self

    def metricas_modelos(self) -> dict:
        salida = {"motor_vision": self.motor_vision, "motor_ocr": self.motor_ocr}
        for nombre in ("resultados_visuales.json", "metricas_texto.json"):
            ruta = os.path.join(DIR_MODELOS, nombre)
            if os.path.exists(ruta):
                with open(ruta, encoding="utf-8") as f:
                    salida[nombre.replace(".json", "")] = json.load(f)
        return salida
