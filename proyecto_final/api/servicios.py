"""
Carga de los servicios de inferencia de la Fase 2 (sin reentrenar nada).

Espera esta estructura:
  fase2/
    nlp_pt.py, asistente_pt.py, clasificador_visual.py      <- código Fase 2
    modelos/modelo_intenciones.joblib                         <- SVM calibrado
    modelos/modelo_empaques.keras                             <- EfficientNetB0 entrenado
    modelos/resultados_visuales.json, metricas_texto.json     <- métricas (opcional)

Si el modelo visual no carga, la API sigue funcionando en modo DEGRADADO (solo texto).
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
sys.path.insert(0, DIR_FASE2)
sys.path.insert(0, RAIZ)


class Servicios:
    def __init__(self):
        self.chatbot = None
        self.vision = None
        self.agente = None
        self.errores_carga: dict[str, str] = {}
        self.tiempos_carga: dict[str, float] = {}

    @property
    def estado(self) -> str:
        if self.chatbot and self.vision:
            return "ok"
        return "degradado" if self.chatbot else "caido"

    def cargar(self):
        from agente.agente_pt import AgentePT, EMPAQUE_COMPATIBLE_DEFAULT

        t = time.perf_counter()
        try:
            from asistente_pt import AsistentePT
            self.chatbot = AsistentePT(os.path.join(DIR_MODELOS, "modelo_intenciones.joblib"),
                                       ruta_registro=os.path.join(RAIZ, "logs", "registro_consultas.json"))
            os.makedirs(os.path.join(RAIZ, "logs"), exist_ok=True)
            self.tiempos_carga["chatbot"] = round(time.perf_counter() - t, 2)
        except Exception as e:  # noqa: BLE001
            self.errores_carga["chatbot"] = repr(e)
            log.exception("No se pudo cargar el chatbot")

        t = time.perf_counter()
        try:
            import tensorflow as tf
            import clasificador_visual as cv
            modelo = tf.keras.models.load_model(os.path.join(DIR_MODELOS, "modelo_empaques.keras"))
            self.vision = cv.crear_clasificador(modelo)
            self.tiempos_carga["vision"] = round(time.perf_counter() - t, 2)
        except Exception as e:  # noqa: BLE001
            self.errores_carga["vision"] = repr(e)
            log.exception("No se pudo cargar el clasificador visual (modo degradado)")

        if self.chatbot:
            try:
                from asistente_pt import EMPAQUE_COMPATIBLE as compat
            except ImportError:
                compat = EMPAQUE_COMPATIBLE_DEFAULT
            self.agente = AgentePT(self.chatbot, self.vision, empaque_compatible=compat)
        return self

    def metricas_modelos(self) -> dict:
        salida = {}
        for nombre in ("resultados_visuales.json", "metricas_texto.json"):
            ruta = os.path.join(DIR_MODELOS, nombre)
            if os.path.exists(ruta):
                with open(ruta, encoding="utf-8") as f:
                    salida[nombre.replace(".json", "")] = json.load(f)
        return salida
