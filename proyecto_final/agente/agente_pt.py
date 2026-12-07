"""
Agente inteligente HÍBRIDO Asistente PT (Proyecto final).

Coordina tres componentes:
  - Chatbot NLP (clasificador de intenciones SVM + base de conocimiento AC-GL-DS2010)
  - Clasificador visual (EfficientNetB0: botella, lata, caja, bolsa)
  - Memoria de sesión (creencias del agente)

Arquitectura:
  1. Percepción      -> limpia el texto y enmascara datos sensibles.
  2. Capa reactiva   -> reflejos inmediatos que no necesitan modelo
                        (texto vacío, peticiones sobre sistemas productivos).
  3. Percepción IA   -> chatbot (intención) y visión (empaque).
  4. Capa deliberativa -> actualiza creencias, arma un plan según la meta
                        (dar una orientación validada) y lo ejecuta.
  5. Decisión        -> RECOMENDAR, RECOMENDAR_CON_ALERTA, PREGUNTAR,
                        ABSTENER, ESCALAR o INFORMAR.
"""
from __future__ import annotations

import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

VERSION_AGENTE = "3.2.0"
UMBRAL_INTENCION = 0.40
UMBRAL_IMAGEN = 0.60
MAX_CARACTERES = 500
MAX_SESIONES = 500
TTL_SESION_SEG = 60 * 60
FUENTE_DEFAULT = "Estándar de datos AC-GL-DS2010 Categoría y Subcategoría PT (versión 28-02-2025)"

# Compatibilidad empaque-Categoría (igual que en asistente_pt.py de la Fase 2)
EMPAQUE_COMPATIBLE_DEFAULT = {
    "botella": {"Agua", "Refrescos", "Bebidas Emergentes", "Cerveza", "Licores", "Fabs"},
    "lata": {"Refrescos", "Bebidas Emergentes", "Cerveza", "Fabs", "Agua"},
    "caja": {"Bebidas Emergentes", "Dulces", "Botanas", "Helados y Paletas", "Mixto / Surtido"},
    "bolsa": {"Botanas", "Dulces", "Helados y Paletas", "Agua"},
}

# Reflejo: verbos de acción sobre sistemas productivos (corrige el recall bajo de fuera_alcance)
_VERBOS_ACCION = r"(aprueb|autoriz|da(r|me)? de alta|dar de baja|registr|modific|actualiz|borr|elimin|crea(r)? (el |un )?material|captur|liber|publica)"
_SISTEMAS = r"(ebx|sap|s/?4|sistema|material|solicitud|alta|catalogo|maestro)"
PATRON_SISTEMA_PRODUCTIVO = re.compile(rf"\b{_VERBOS_ACCION}\w*\b.*\b{_SISTEMAS}\b|\b{_SISTEMAS}\b.*\b{_VERBOS_ACCION}\w*")
# Preguntas ("¿quién da de alta...?") no son órdenes: van a area_responsable
PATRON_PREGUNTA = re.compile(r"^\W*(quien|quienes|como|donde|cuando|que|cual|puedo|se puede|es posible)\b")
_PATRON_CORREO = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PATRON_NUMERO_LARGO = re.compile(r"\b\d{8,}\b")

# Si el agente pidió el contenido del producto, cualquier respuesta que no sea de este tipo se toma como descripción
INTENCIONES_CONVERSACIONALES = {"saludo", "despedida", "agradecimiento", "area_responsable", "fuera_alcance",
                                "estadisticas", "ayuda", "definicion_categoria", "definicion_subcategoria"}
# Intenciones "generales" que se reinterpretan como orientación si el texto trae un producto reconocible
INTENCIONES_REINTERPRETABLES = {"definicion_categoria", "definicion_subcategoria", "analizar_imagen",
                                "desconocida", "ayuda", "campos_referencia", "ejemplo_clasificacion"}
DESCARGO = "Es una recomendación preliminar; la valida Gobierno de Datos."


def _normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def enmascarar(texto: str) -> str:
    texto = _PATRON_CORREO.sub("[correo]", texto)
    return _PATRON_NUMERO_LARGO.sub("[numero]", texto)


def _normalizar_imagen(resultado) -> Optional[dict]:
    """Acepta (clase, confianza) de crear_clasificador() o un dict {'empaque', 'confianza'}."""
    if not resultado:
        return None
    if isinstance(resultado, dict):
        clase, conf = resultado.get("empaque"), resultado.get("confianza")
    else:
        clase, conf = resultado[0], resultado[1]
    if clase is None or conf is None:
        return None
    return {"empaque": str(clase), "confianza": float(conf)}


@dataclass
class EstadoSesion:
    """Creencias del agente para una conversación."""
    ultima_orientacion: Optional[dict] = None
    ultimo_empaque: Optional[dict] = None
    esperando_contenido: bool = False
    turnos: int = 0
    ultimo_uso: float = field(default_factory=time.time)


class AgentePT:
    def __init__(
        self,
        chatbot: Any,
        clasificador_imagen: Optional[Callable[[str], Any]] = None,
        empaque_compatible: Optional[dict] = None,
        umbral_intencion: float = UMBRAL_INTENCION,
        umbral_imagen: float = UMBRAL_IMAGEN,
    ):
        self.chatbot = chatbot
        self.clasificador_imagen = clasificador_imagen
        self.empaque_compatible = empaque_compatible or EMPAQUE_COMPATIBLE_DEFAULT
        self.umbral_intencion = umbral_intencion
        self.umbral_imagen = umbral_imagen
        self._sesiones: dict[str, EstadoSesion] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ memoria
    def _estado(self, sesion_id: str) -> EstadoSesion:
        with self._lock:
            ahora = time.time()
            for sid in [s for s, e in self._sesiones.items() if ahora - e.ultimo_uso > TTL_SESION_SEG]:
                del self._sesiones[sid]
            if len(self._sesiones) >= MAX_SESIONES and sesion_id not in self._sesiones:
                mas_vieja = min(self._sesiones, key=lambda s: self._sesiones[s].ultimo_uso)
                del self._sesiones[mas_vieja]
            estado = self._sesiones.setdefault(sesion_id, EstadoSesion())
            estado.ultimo_uso = ahora
            return estado

    def reiniciar(self, sesion_id: str) -> None:
        with self._lock:
            self._sesiones.pop(sesion_id, None)

    @property
    def sesiones_activas(self) -> int:
        return len(self._sesiones)

    # ------------------------------------------------------------------ ciclo
    def procesar(self, texto: str, ruta_imagen: Optional[str] = None, sesion_id: str = "default") -> dict:
        t0 = time.perf_counter()
        traza: list[dict] = []
        estado = self._estado(sesion_id)
        estado.turnos += 1

        def paso(capa, componente, detalle, inicio):
            traza.append({"paso": len(traza) + 1, "capa": capa, "componente": componente,
                          "detalle": detalle, "ms": round((time.perf_counter() - inicio) * 1000, 1)})

        # 1. Percepción
        t = time.perf_counter()
        texto = enmascarar((texto or "").strip()[:MAX_CARACTERES])
        paso("percepcion", "entrada", f"texto de {len(texto)} caracteres; imagen={'sí' if ruta_imagen else 'no'}", t)

        # 2. Capa reactiva
        t = time.perf_counter()
        if not texto and not ruta_imagen:
            paso("reactiva", "reflejo", "entrada vacía -> pedir consulta", t)
            return self._salida("PREGUNTAR", "Escribe tu consulta o adjunta una foto del producto.",
                                None, 0.0, None, None, traza, t0)
        if texto and PATRON_SISTEMA_PRODUCTIVO.search(_normalizar(texto)) \
                and not PATRON_PREGUNTA.search(_normalizar(texto)):
            paso("reactiva", "reflejo", "petición de acción sobre sistema productivo -> abstención inmediata", t)
            return self._salida("ABSTENER",
                                "No registro, apruebo ni modifico información en sistemas productivos (EBX/SAP). "
                                "Esa acción la realiza el área responsable con su flujo de aprobación.",
                                "fuera_alcance", 1.0, None, None, traza, t0)
        paso("reactiva", "reflejo", "sin reflejos activados", t)

        # 3a. Percepción NLP
        intencion, confianza, top3 = "sin_texto", 0.0, []
        if texto:
            t = time.perf_counter()
            intencion, confianza, top3 = self.chatbot.detectar_intencion(texto)
            confianza = float(confianza)
            if confianza < self.umbral_intencion:
                intencion = "desconocida"
            paso("percepcion", "chatbot NLP", f"intención={intencion} ({confianza:.0%})", t)

        # 3b. Percepción visual
        imagen = None
        if ruta_imagen:
            t = time.perf_counter()
            if self.clasificador_imagen is None:
                paso("percepcion", "clasificador visual", "no disponible (modo degradado)", t)
            else:
                imagen = _normalizar_imagen(self.clasificador_imagen(ruta_imagen))
                if imagen:
                    imagen["concluyente"] = imagen["confianza"] >= self.umbral_imagen
                paso("percepcion", "clasificador visual",
                     f"empaque={imagen['empaque']} ({imagen['confianza']:.0%})" if imagen else "sin resultado", t)

        # 4. Capa deliberativa
        if imagen and imagen["concluyente"]:
            estado.ultimo_empaque = imagen

        # 4a. Reinterpretación: pregunta general que en realidad trae un producto reconocible
        if texto and intencion in INTENCIONES_REINTERPRETABLES:
            t = time.perf_counter()
            previa = self.chatbot.orientar(texto)
            if previa.get("estado") in ("recomendacion", "abstencion"):
                paso("deliberativa", "reinterpretación",
                     f"'{intencion}' -> orientar_clasificacion (el texto contiene un producto reconocible)", t)
                intencion = "orientar_clasificacion"

        t = time.perf_counter()
        plan = self._planear(intencion, texto, imagen, estado)
        paso("deliberativa", "planificador", "plan: " + " -> ".join(plan), t)
        return self._ejecutar(plan, texto, intencion, confianza, top3, imagen, estado, traza, paso, t0)

    # ------------------------------------------------------------------ deliberación
    def _planear(self, intencion, texto, imagen, estado) -> list[str]:
        if imagen and not imagen["concluyente"]:
            return ["pedir_otra_foto"]
        responde_a_pregunta = estado.esperando_contenido and intencion not in INTENCIONES_CONVERSACIONALES
        if intencion == "orientar_clasificacion" or responde_a_pregunta:
            plan = ["orientar_con_reglas"]
            if imagen or estado.ultimo_empaque:
                plan.append("validar_coherencia_empaque")
            return plan + ["decidir"]
        if imagen:  # foto sin descripción del contenido
            return ["recordar_empaque", "preguntar_contenido"]
        if intencion == "area_responsable":
            return ["consultar_memoria", "responder_area"]
        if intencion == "desconocida":
            return ["registrar_consulta", "pedir_reformular"]
        return ["delegar_chatbot"]

    def _ejecutar(self, plan, texto, intencion, confianza, top3, imagen, estado, traza, paso, t0):
        accion, partes, orientacion = "INFORMAR", [], None
        for tarea in plan:
            t = time.perf_counter()
            if tarea == "pedir_otra_foto":
                accion = "PREGUNTAR"
                partes.append(f"La foto no es concluyente (confianza {imagen['confianza']:.0%}). "
                              "Toma otra con el producto completo, de frente y con buena luz.")
                paso("deliberativa", "decisión", "imagen bajo umbral -> pedir otra foto", t)
            elif tarea == "orientar_con_reglas":
                orientacion = dict(self.chatbot.orientar(texto))
                paso("deliberativa", "base de conocimiento",
                     f"estado={orientacion.get('estado')} categoria={orientacion.get('categoria')} "
                     f"reglas={orientacion.get('reglas')}", t)
            elif tarea == "validar_coherencia_empaque":
                emp = imagen or estado.ultimo_empaque
                cat = (orientacion or {}).get("categoria")
                ok = (not cat) or cat in self.empaque_compatible.get(emp["empaque"], set())
                if orientacion is not None:
                    orientacion["empaque"] = emp["empaque"]
                    orientacion["empaque_coherente"] = ok
                paso("deliberativa", "validación cruzada",
                     f"{emp['empaque']} vs {cat}: {'coherente' if ok else 'INCOHERENTE'}", t)
            elif tarea == "decidir":
                accion, texto_dec = self._decidir(orientacion, imagen or estado.ultimo_empaque)
                partes.append(texto_dec)
                if accion.startswith("RECOMENDAR"):
                    estado.ultima_orientacion = orientacion
                    estado.esperando_contenido = False
                elif accion == "PREGUNTAR":
                    estado.esperando_contenido = True
                paso("deliberativa", "decisión", f"acción={accion}", t)
            elif tarea == "recordar_empaque":
                estado.esperando_contenido = True
                paso("deliberativa", "memoria", f"empaque guardado: {imagen['empaque']}", t)
            elif tarea == "preguntar_contenido":
                accion = "PREGUNTAR"
                partes.append(f"La imagen parece mostrar una {imagen['empaque']} (confianza {imagen['confianza']:.0%}). "
                              "El empaque por sí solo no define la Categoría. ¿Qué contiene el producto? "
                              "Por ejemplo: 'refresco sabor naranja'.")
                paso("deliberativa", "decisión", "falta contenido -> preguntar", t)
            elif tarea == "consultar_memoria":
                paso("deliberativa", "memoria",
                     "orientación previa encontrada" if estado.ultima_orientacion else "sin orientación previa", t)
            elif tarea == "responder_area":
                o = estado.ultima_orientacion
                if o:
                    partes.append(f"Para la orientación anterior ({o.get('categoria')} / {o.get('subcategoria', '-')}), "
                                  "la revisión previa la hace Datos Centrales y la validación final Gobierno de Datos.")
                else:
                    accion = "PREGUNTAR"
                    partes.append("Aún no tengo una clasificación en esta conversación. Descríbeme el producto primero.")
                paso("deliberativa", "decisión", f"acción={accion}", t)
            elif tarea == "registrar_consulta":
                paso("deliberativa", "registro", "consulta no reconocida registrada (texto enmascarado)", t)
            elif tarea == "pedir_reformular":
                accion = "PREGUNTAR"
                partes.append("No entendí bien tu consulta. ¿Me la puedes decir de otra forma? "
                              "Ejemplo: 'clasifica agua mineral con sabor'.")
                paso("deliberativa", "decisión", "confianza baja -> pedir reformular", t)
            elif tarea == "delegar_chatbot":
                r = self.chatbot.responder(texto, None)
                partes.append(r.get("texto", ""))
                paso("deliberativa", "chatbot NLP", f"respuesta directa para '{intencion}'", t)
        return self._salida(accion, " ".join(p for p in partes if p), intencion, confianza,
                            imagen, orientacion, traza, t0, top3)

    def _decidir(self, orientacion, empaque):
        o = orientacion or {}
        estado = o.get("estado")
        motivo = o.get("motivo") or o.get("mensaje") or ""
        if estado == "falta_informacion":
            return "PREGUNTAR", (f"{motivo} Describe el contenido, por ejemplo 'refresco sabor naranja'.").strip()
        if estado != "recomendacion":
            opciones = o.get("opciones") or []
            detalle = ("; ".join(f"{c} / {s}" for c, s in opciones)) if opciones else ""
            texto = "Me abstengo: " + (f"la descripción encaja en varias opciones ({detalle})." if detalle
                                       else (motivo or "la descripción no alcanza para orientar."))
            return "ESCALAR", texto + " Escala el caso a Gobierno de Datos."
        reglas = o.get("reglas") or o.get("regla") or "-"
        if isinstance(reglas, (list, tuple)):
            reglas = ", ".join(reglas)
        base = (f"Orientación: Categoría '{o.get('categoria')}', Subcategoría '{o.get('subcategoria', '-')}' "
                f"({reglas}; {o.get('fuente', FUENTE_DEFAULT)}).")
        if o.get("por_marca"):
            base += " Se infirió por la marca; confirma el contenido."
        if empaque:
            base = f"La imagen parece mostrar una {empaque['empaque']} (confianza {empaque['confianza']:.0%}). " + base
        if o.get("empaque_coherente") is False:
            return "RECOMENDAR_CON_ALERTA", (base + " El empaque detectado no es habitual para esa Categoría; "
                                              "se recomienda revisión de Gobierno de Datos. " + DESCARGO)
        return "RECOMENDAR", base + " " + DESCARGO

    @staticmethod
    def _salida(accion, texto, intencion, confianza, imagen, orientacion, traza, t0, top3=None):
        return {
            "accion": accion,
            "respuesta": texto,
            "intencion": intencion,
            "confianza_intencion": round(float(confianza), 4),
            "top3": [(i, round(float(p), 4)) for i, p in (top3 or [])],
            "imagen": imagen,
            "orientacion": orientacion,
            "traza": traza,
            "latencia_ms": round((time.perf_counter() - t0) * 1000, 1),
            "version_agente": VERSION_AGENTE,
        }
