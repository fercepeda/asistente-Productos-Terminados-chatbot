"""
API REST (Flask) del Asistente PT - Proyecto final.

Endpoints
  GET  /health                  estado de la API y de cada modelo
  POST /api/v1/chat             {"texto"} -> intención, confianza, top-3
  POST /api/v1/imagen           multipart "imagen" -> empaque y confianza
  POST /api/v1/agente           multipart "texto", "imagen"(opc), "sesion_id" -> respuesta coordinada + traza
  POST /api/v1/sesion/reiniciar {"sesion_id"}
  GET  /api/v1/metricas         monitoreo (latencias, errores) + métricas de los modelos

Ejecutar:  python -m api.app      (puerto 5000 por defecto)
"""
import logging
import os
import tempfile
import time
import uuid
from collections import defaultdict, deque

from flask import Flask, g, jsonify, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from agente.agente_pt import _normalizar_imagen
from api.monitoreo import Monitor
from api.servicios import Servicios

VERSION_API = "1.0.1"
EXTENSIONES = {"jpg", "jpeg", "png", "webp"}
MAX_MB = 5
API_KEY = os.getenv("API_KEY", "")            # si se define, se exige el header X-API-Key
LIMITE_POR_MIN = int(os.getenv("LIMITE_POR_MIN", "60"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("asistente_pt.api")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
app.json.ensure_ascii = False

monitor = Monitor()
servicios = Servicios().cargar()
_peticiones_ip = defaultdict(lambda: deque(maxlen=LIMITE_POR_MIN))


class ErrorAPI(Exception):
    def __init__(self, status, codigo, mensaje):
        super().__init__(mensaje)
        self.status, self.codigo, self.mensaje = status, codigo, mensaje


def error_json(status, codigo, mensaje):
    return jsonify({"ok": False, "error": {"codigo": codigo, "mensaje": mensaje},
                    "request_id": getattr(g, "request_id", None)}), status


# ---------------------------------------------------------------- middleware
@app.before_request
def antes():
    g.request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
    g.t0 = time.perf_counter()
    g.extra = {}
    if request.path == "/health":
        return None
    if API_KEY and request.headers.get("X-API-Key") != API_KEY:
        raise ErrorAPI(401, "NO_AUTORIZADO", "Falta o es inválida la llave X-API-Key.")
    ip = request.headers.get("CF-Connecting-IP", request.remote_addr or "?")
    ventana = _peticiones_ip[ip]
    ahora = time.time()
    if len(ventana) == ventana.maxlen and ahora - ventana[0] < 60:
        raise ErrorAPI(429, "DEMASIADAS_SOLICITUDES", "Límite de solicitudes por minuto alcanzado. Intenta en un momento.")
    ventana.append(ahora)


@app.after_request
def despues(resp):
    ms = (time.perf_counter() - getattr(g, "t0", time.perf_counter())) * 1000
    resp.headers["X-Request-ID"] = getattr(g, "request_id", "-")
    resp.headers["X-Response-Time-ms"] = f"{ms:.1f}"
    monitor.registrar(request.path, resp.status_code, ms, getattr(g, "request_id", "-"), getattr(g, "extra", {}))
    return resp


@app.errorhandler(ErrorAPI)
def manejar_error_api(e):
    return error_json(e.status, e.codigo, e.mensaje)


@app.errorhandler(413)
def demasiado_grande(_):
    return error_json(413, "ARCHIVO_GRANDE", f"La imagen supera {MAX_MB} MB.")


@app.errorhandler(HTTPException)
def http_error(e):
    return error_json(e.code, e.name.upper().replace(" ", "_"), e.description)


@app.errorhandler(Exception)
def error_inesperado(e):
    log.exception("Error no controlado [%s]", getattr(g, "request_id", "-"))
    return error_json(500, "ERROR_INTERNO", "Ocurrió un error interno. Intenta de nuevo; si persiste, repórtalo con el request_id.")


# ---------------------------------------------------------------- utilidades
def requiere(*componentes):
    for c in componentes:
        if getattr(servicios, c) is None:
            raise ErrorAPI(503, "SERVICIO_NO_DISPONIBLE", f"El componente '{c}' no está cargado. Revisa /health.")


def texto_de_peticion(obligatorio=True):
    datos = request.get_json(silent=True) or request.form
    texto = (datos.get("texto") or "").strip()
    if obligatorio and not texto:
        raise ErrorAPI(400, "TEXTO_VACIO", "El campo 'texto' es obligatorio.")
    if len(texto) > 500:
        raise ErrorAPI(400, "TEXTO_LARGO", "El texto no debe superar 500 caracteres.")
    return texto, datos


def guardar_imagen(obligatoria=True):
    archivo = request.files.get("imagen")
    if archivo is None or not archivo.filename:
        if obligatoria:
            raise ErrorAPI(400, "IMAGEN_FALTANTE", "Adjunta una imagen en el campo 'imagen'.")
        return None
    ext = archivo.filename.rsplit(".", 1)[-1].lower()
    if ext not in EXTENSIONES:
        raise ErrorAPI(415, "FORMATO_NO_SOPORTADO", "Formatos válidos: JPG, PNG o WEBP.")
    fd, ruta = tempfile.mkstemp(suffix="." + ext)
    with os.fdopen(fd, "wb") as f:
        archivo.save(f)
    try:
        with Image.open(ruta) as im:
            im.verify()
    except (UnidentifiedImageError, OSError):
        os.remove(ruta)
        raise ErrorAPI(422, "IMAGEN_INVALIDA", "El archivo no es una imagen válida o está dañado.")
    return ruta


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return jsonify({"ok": servicios.estado != "caido", "estado": servicios.estado, "version": VERSION_API,
                    "componentes": {"chatbot": servicios.chatbot is not None,
                                    "clasificador_visual": servicios.vision is not None,
                                    "agente": servicios.agente is not None},
                    "errores_carga": servicios.errores_carga, "tiempos_carga_seg": servicios.tiempos_carga,
                    "uptime_seg": monitor.resumen()["uptime_seg"]}), (200 if servicios.estado != "caido" else 503)


@app.post("/api/v1/chat")
def chat():
    requiere("chatbot")
    texto, _ = texto_de_peticion()
    intencion, confianza, top3 = servicios.chatbot.detectar_intencion(texto)
    g.extra = {"intencion": intencion}
    return jsonify({"ok": True, "intencion": intencion, "confianza": round(float(confianza), 4),
                    "top3": [(i, round(float(p), 4)) for i, p in top3], "request_id": g.request_id})


@app.post("/api/v1/imagen")
def imagen():
    requiere("vision")
    ruta = guardar_imagen()
    try:
        # crear_clasificador() regresa (clase, confianza); se normaliza a dict
        r = _normalizar_imagen(servicios.vision(ruta))
    finally:
        os.remove(ruta)
    if r is None:
        raise ErrorAPI(500, "SIN_RESULTADO", "El clasificador visual no devolvió resultado.")
    g.extra = {"empaque": r["empaque"]}
    return jsonify({"ok": True, "empaque": r["empaque"], "confianza": round(r["confianza"], 4),
                    "request_id": g.request_id})


@app.post("/api/v1/agente")
def agente():
    requiere("agente")
    texto, datos = texto_de_peticion(obligatorio=False)
    sesion_id = (datos.get("sesion_id") or "anonima")[:64]
    ruta = guardar_imagen(obligatoria=False)
    try:
        r = servicios.agente.procesar(texto, ruta, sesion_id)
    finally:
        if ruta:
            os.remove(ruta)
    g.extra = {"accion": r["accion"], "intencion": r["intencion"],
               "empaque": (r["imagen"] or {}).get("empaque"), "len_texto": len(texto)}
    return jsonify({"ok": True, **r, "request_id": g.request_id})


@app.post("/api/v1/sesion/reiniciar")
def reiniciar():
    requiere("agente")
    datos = request.get_json(silent=True) or request.form
    servicios.agente.reiniciar((datos.get("sesion_id") or "anonima")[:64])
    return jsonify({"ok": True})


@app.get("/api/v1/metricas")
def metricas():
    return jsonify({"ok": True, "api": monitor.resumen(),
                    "sesiones_activas": servicios.agente.sesiones_activas if servicios.agente else 0,
                    "modelos": servicios.metricas_modelos()})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), threaded=True)
