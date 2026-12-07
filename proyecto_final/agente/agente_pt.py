"""
Agente inteligente HÍBRIDO del Asistente PT (Proyecto final) - v4.0.0

Coordina cuatro fuentes de información:
  - Chatbot NLP (SVM de intenciones + reglas AC-GL-DS2010 de asistente_pt.py)
  - Clasificador visual (EfficientNetB0: botella, lata, caja, bolsa)
  - Lector de etiquetas OCR (opcional: EasyOCR o Tesseract) para leer la marca
  - Diccionario de marcas del agente (marca -> descripción que entienden las reglas)
  - Memoria de sesión (creencias)

Ciclo:
  1. Percepción       -> limpia el texto, enmascara datos sensibles.
  2. Capa reactiva    -> reflejos: entrada vacía, órdenes sobre EBX/SAP.
  3. Percepción IA    -> intención (SVM), empaque (CNN), texto de la etiqueta (OCR).
  4. Comprensión      -> busca el PRODUCTO en tres fuentes, en este orden de confianza:
                         descripción escrita > marca escrita > marca leída en la etiqueta.
                         La intención del SVM se usa como pista, no como verdad absoluta.
  5. Deliberación     -> arma un plan según lo que sabe y lo que le falta.
  6. Decisión         -> RECOMENDAR, RECOMENDAR_CON_ALERTA, PREGUNTAR, ABSTENER,
                         ESCALAR o INFORMAR. Cada paso queda en la traza.

Cambios v4.0.0 (respecto a 3.2.0):
  - Lee la etiqueta con OCR y aplica las reglas de marca (retroalimentación del Avance 2).
  - Diccionario de marcas del agente: "huekos", "sprite", "gatorade", "corona"... ya se entienden.
  - Contraste texto vs etiqueta: si el usuario dice "bebida energética" y la etiqueta dice
    "Coca-Cola", alerta la contradicción.
  - Detecta el producto aunque el SVM se equivoque de intención (p. ej. "hola, clasifica una
    cerveza" o "¿qué categoría es esta ciel?").
  - Memoria del empaque ya no se "pega": solo se usa para contestar la pregunta del agente.
  - Preguntas útiles: sugiere contenidos habituales según el empaque detectado.
  - Si no entiende, ofrece "¿quisiste decir...?" con las intenciones más probables.
  - Si preguntan "¿qué categoría es este producto?" sin foto ni descripción, pide el dato.
  - Si la foto no es concluyente pero el texto trae el producto, igual orienta.
  - "¿Quién valida la cerveza?" orienta y además responde el área.
"""
from __future__ import annotations

import difflib
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

VERSION_AGENTE = "4.0.0"
UMBRAL_INTENCION = 0.40
UMBRAL_INTENCION_FUERTE = 0.60
UMBRAL_IMAGEN = 0.60
MAX_CARACTERES = 500
MAX_SESIONES = 500
TTL_SESION_SEG = 60 * 60
FUENTE_DEFAULT = "Estándar de datos AC-GL-DS2010 Categoría y Subcategoría PT (versión 28-02-2025)"
DESCARGO = "Es una recomendación preliminar; la valida Gobierno de Datos."

EMPAQUE_COMPATIBLE_DEFAULT = {
    "botella": {"Agua", "Refrescos", "Bebidas Emergentes", "Cerveza", "Licores", "Fabs"},
    "lata": {"Refrescos", "Bebidas Emergentes", "Cerveza", "Fabs", "Agua"},
    "caja": {"Bebidas Emergentes", "Dulces", "Botanas", "Helados y Paletas", "Mixto / Surtido"},
    "bolsa": {"Botanas", "Dulces", "Helados y Paletas", "Agua"},
}

# Diccionario de marcas del agente: marca -> descripción con palabras que entienden las reglas R01-R32.
# Complementa las 7 marcas de asistente_pt.py (M01-M07). Siempre se marca como "inferido por marca".
# Se evitan marcas que también son palabras comunes (sol, modelo, victoria, joya...).
MARCAS_AGENTE = {
    # Refrescos
    "coca cola": "refresco cola", "cocacola": "refresco cola", "pepsi": "refresco cola", "big cola": "refresco cola",
    "sprite": "refresco sabor", "sidral mundet": "refresco sabor", "mundet": "refresco sabor",
    "manzana lift": "refresco sabor", "senzao": "refresco sabor", "jarritos": "refresco sabor",
    "squirt": "refresco toronja", "fresca toronja": "refresco toronja", "mirinda": "refresco naranja",
    "seven up": "refresco sabor", "7up": "refresco sabor",
    # Agua
    "bonafont": "agua purificada", "epura": "agua purificada", "electropura": "agua purificada",
    "santorini": "agua purificada", "nestle pureza vital": "agua purificada",
    "penafiel": "agua mineral", "peñafiel": "agua mineral", "perrier": "agua mineral",
    "san pellegrino": "agua mineral", "topochico": "agua mineral",
    "ciel exprim": "agua saborizada", "vitaminwater": "agua saborizada",
    # Bebidas emergentes
    "red bull": "bebida energetica", "redbull": "bebida energetica", "amper": "bebida energetica",
    "vive100": "bebida energetica", "rockstar": "bebida energetica",
    "gatorade": "bebida isotonica", "electrolit": "bebida electrolitos", "suerox": "bebida electrolitos",
    "jumex": "jugo", "boing": "jugo", "santa clara jugo": "jugo", "fuze tea": "te listo", "fuze": "te listo",
    "lipton": "te listo",
    # Cerveza / Fabs / Licores
    "corona": "cerveza", "tecate": "cerveza", "heineken": "cerveza", "bohemia": "cerveza",
    "carta blanca": "cerveza", "dos equis": "cerveza", "michelob": "cerveza", "pacifico": "cerveza",
    "stella artois": "cerveza", "budweiser": "cerveza", "modelo especial": "cerveza", "negra modelo": "cerveza",
    "white claw": "hard seltzer", "topo chico hard seltzer": "hard seltzer",
    "jose cuervo": "tequila", "don julio": "tequila", "smirnoff": "vodka", "absolut": "vodka",
    # Botanas
    "bokados": "botana maiz", "huekos": "botana maiz", "sabritas": "papas", "ruffles": "papas",
    "doritos": "botana maiz", "cheetos": "botana maiz", "takis": "botana maiz", "tostitos": "botana maiz",
    "churrumais": "botana maiz", "fritos": "botana maiz", "barcel": "botana maiz", "rancheritos": "botana maiz",
    "pringles": "papas", "act ii": "palomitas", "palomitas": "palomitas",
    # Dulces / Helados
    "carlos v": "chocolate", "hershey": "chocolate", "hersheys": "chocolate", "kinder": "chocolate",
    "snickers": "chocolate", "milky way": "chocolate", "trident": "chicle", "clorets": "chicle",
    "bubbaloo": "chicle", "panditas": "gomitas", "gomilocas": "gomitas", "magnum": "helado",
    "holanda": "helado",
}
_MARCAS_UNA_PALABRA = {m for m in MARCAS_AGENTE if " " not in m and len(m) >= 5}

# Reflejo: verbos de acción sobre sistemas productivos
_VERBOS_ACCION = r"(aprueb|autoriz|da(r|me)? de alta|dar de baja|registr|modific|actualiz|borr|elimin|crea(r)? (el |un )?material|captur|liber|publica)"
_SISTEMAS = r"(ebx|sap|s/?4|sistema|material|solicitud|alta|catalogo|maestro)"
PATRON_SISTEMA_PRODUCTIVO = re.compile(rf"\b{_VERBOS_ACCION}\w*\b.*\b{_SISTEMAS}\b|\b{_SISTEMAS}\b.*\b{_VERBOS_ACCION}\w*")
PATRON_PREGUNTA = re.compile(r"^\W*(quien|quienes|como|donde|cuando|que|cual|puedo|se puede|es posible)\b")
PATRON_REFERENCIA = re.compile(r"\b(este|esta|esto|estos|estas|ese|esa|eso|mi|el|la)\s+(producto|articulo|material|cosa|sku)\b|\besto\b|\beso\b")
PATRON_PIDE_ETIQUETA = re.compile(r"\b(marca|etiqueta|logo|dice|leer|lees|texto|escrito)\b")
_PATRON_CORREO = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PATRON_NUMERO_LARGO = re.compile(r"\b\d{8,}\b")

# Intenciones del SVM que, con confianza alta y SIN producto en el texto, se respetan tal cual
INTENCIONES_CONVERSACIONALES = {"saludo", "despedida", "agradecimiento", "area_responsable", "fuera_alcance",
                                "estadisticas", "ayuda", "definicion_categoria", "definicion_subcategoria",
                                "campos_referencia", "ejemplo_clasificacion", "valor_nuevo", "producto_mixto"}
SUGERENCIAS_INTENCION = {
    "orientar_clasificacion": "clasificar un producto (ej. 'clasifica agua mineral con sabor')",
    "definicion_categoria": "saber qué es una Categoría",
    "definicion_subcategoria": "saber qué es una Subcategoría",
    "campos_referencia": "saber qué datos se necesitan para clasificar",
    "ejemplo_clasificacion": "ver un ejemplo de cómo preguntar",
    "area_responsable": "saber quién valida la clasificación",
    "producto_mixto": "clasificar un combo o paquete con varios productos",
    "valor_nuevo": "proponer un valor que no está en el catálogo",
    "analizar_imagen": "analizar la foto de un empaque",
    "ayuda": "ver qué puedo hacer",
}


def _normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFD", (texto or "").lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-zñ0-9\s]", " ", texto)).strip()


def enmascarar(texto: str) -> str:
    texto = _PATRON_CORREO.sub("[correo]", texto)
    return _PATRON_NUMERO_LARGO.sub("[numero]", texto)


def buscar_marca(texto: str, difuso: bool = False) -> Optional[str]:
    """Busca una marca del diccionario del agente. difuso=True tolera errores de OCR."""
    t = f" {_normalizar(texto)} "
    for marca in sorted(MARCAS_AGENTE, key=len, reverse=True):  # primero las de varias palabras
        if f" {marca} " in t:
            return marca
    if difuso:
        for palabra in t.split():
            if len(palabra) >= 5:
                parecida = difflib.get_close_matches(palabra, _MARCAS_UNA_PALABRA, n=1, cutoff=0.82)
                if parecida:
                    return parecida[0]
    return None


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
    empaque_pendiente: Optional[dict] = None     # foto que espera descripción
    etiqueta_pendiente: Optional[str] = None     # texto OCR de esa foto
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
        lector_etiqueta: Optional[Callable[[str], dict]] = None,
    ):
        self.chatbot = chatbot
        self.clasificador_imagen = clasificador_imagen
        self.lector_etiqueta = lector_etiqueta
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

    # ------------------------------------------------------------------ comprensión
    def _comprender(self, texto: str, fuente: str) -> Optional[dict]:
        """Busca un producto en un texto. Regresa la orientación con su origen, o None."""
        if not texto:
            return None
        o = dict(self.chatbot.orientar(texto))
        if o.get("estado") in ("recomendacion", "abstencion"):
            o["origen"] = fuente
            return o
        marca = buscar_marca(texto, difuso=(fuente == "etiqueta"))
        if marca:
            o = dict(self.chatbot.orientar(MARCAS_AGENTE[marca]))
            if o.get("estado") == "recomendacion":
                o["por_marca"] = True
                o["marca"] = marca
                o["reglas"] = [f"marca '{marca}'"] + list(o.get("reglas") or [])
                o["origen"] = fuente
                return o
        return None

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
        norm = _normalizar(texto)
        paso("percepcion", "entrada", f"texto de {len(texto)} caracteres; imagen={'sí' if ruta_imagen else 'no'}", t)

        # 2. Capa reactiva
        t = time.perf_counter()
        if not texto and not ruta_imagen:
            paso("reactiva", "reflejo", "entrada vacía -> pedir consulta", t)
            return self._salida("PREGUNTAR", "Escribe tu consulta o adjunta una foto del producto.",
                                None, 0.0, None, None, traza, t0)
        if texto and PATRON_SISTEMA_PRODUCTIVO.search(norm) and not PATRON_PREGUNTA.search(norm):
            paso("reactiva", "reflejo", "petición de acción sobre sistema productivo -> abstención inmediata", t)
            return self._salida("ABSTENER",
                                "No registro, apruebo ni modifico información en sistemas productivos (EBX/SAP). "
                                "Esa acción la realiza el área responsable con su flujo de aprobación.",
                                "fuera_alcance", 1.0, None, None, traza, t0)
        paso("reactiva", "reflejo", "sin reflejos activados", t)

        # 3a. Intención (SVM)
        intencion, confianza, top3 = "sin_texto", 0.0, []
        if texto:
            t = time.perf_counter()
            intencion, confianza, top3 = self.chatbot.detectar_intencion(texto)
            confianza = float(confianza)
            if confianza < self.umbral_intencion:
                intencion = "desconocida"
            paso("percepcion", "chatbot NLP", f"intención={intencion} ({confianza:.0%})", t)

        # 3b. Empaque (CNN) y 3c. etiqueta (OCR)
        imagen, etiqueta = None, None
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
            if self.lector_etiqueta is not None:
                t = time.perf_counter()
                try:
                    etiqueta = (self.lector_etiqueta(ruta_imagen) or {}).get("texto", "").strip() or None
                except Exception as e:  # noqa: BLE001  el OCR nunca debe tumbar al agente
                    paso("percepcion", "lector de etiqueta (OCR)", f"error: {type(e).__name__}", t)
                else:
                    paso("percepcion", "lector de etiqueta (OCR)",
                         f"leído: '{etiqueta[:80]}'" if etiqueta else "no se leyó texto útil", t)

        # 4. Comprensión: ¿de qué producto se habla?
        t = time.perf_counter()
        prod_texto = self._comprender(texto, "texto")
        prod_etiqueta = self._comprender(etiqueta, "etiqueta") if etiqueta else None
        paso("comprension", "detector de producto",
             f"texto -> {self._resumen(prod_texto)}; etiqueta -> {self._resumen(prod_etiqueta)}", t)

        # 5. Plan
        t = time.perf_counter()
        plan, contexto = self._planear(texto, norm, intencion, confianza, imagen, etiqueta,
                                       prod_texto, prod_etiqueta, estado)
        paso("deliberativa", "planificador", "plan: " + " -> ".join(plan), t)

        # 6. Ejecución
        return self._ejecutar(plan, contexto, texto, intencion, confianza, top3, imagen, etiqueta,
                              estado, traza, paso, t0)

    @staticmethod
    def _resumen(o):
        if not o:
            return "sin producto"
        if o.get("estado") == "abstencion":
            return "ambiguo"
        return f"{o.get('categoria')} / {o.get('subcategoria')}" + (f" (marca {o['marca']})" if o.get("marca") else "")

    # ------------------------------------------------------------------ deliberación
    def _planear(self, texto, norm, intencion, confianza, imagen, etiqueta, prod_texto, prod_etiqueta, estado):
        ctx = {}
        foto_ok = bool(imagen and imagen["concluyente"])
        foto_dudosa = bool(imagen and not imagen["concluyente"])

        # Empaque disponible: el de esta foto o el que quedó esperando descripción
        empaque = imagen if foto_ok else (estado.empaque_pendiente if estado.esperando_contenido else None)
        ctx["empaque"] = empaque
        if foto_ok:
            ctx["etiqueta_ctx"] = prod_etiqueta
        elif estado.esperando_contenido and estado.etiqueta_pendiente:
            ctx["etiqueta_ctx"] = self._comprender(estado.etiqueta_pendiente, "etiqueta")
        else:
            ctx["etiqueta_ctx"] = prod_etiqueta

        fuerte = confianza >= UMBRAL_INTENCION_FUERTE

        # a) Combo / paquete
        if intencion == "producto_mixto" and fuerte:
            ctx["orientacion"] = dict(self.chatbot.orientar("producto mixto"))
            ctx["orientacion"]["origen"] = "texto"
            return ["orientar", "validar_empaque", "decidir"], ctx

        # b) Hay producto en el texto (aunque el SVM haya dicho otra cosa)
        if prod_texto:
            ctx["orientacion"] = prod_texto
            plan = ["orientar"]
            if foto_dudosa:
                plan.append("avisar_foto_dudosa")
            plan += ["contrastar_etiqueta", "validar_empaque", "decidir"]
            if intencion == "area_responsable":
                plan.append("agregar_area")
            return plan, ctx

        # c) Respuesta a "¿qué contiene?" que no trae un producto reconocible
        if estado.esperando_contenido and texto and intencion not in INTENCIONES_CONVERSACIONALES - {"ayuda"}:
            ctx["orientacion"] = dict(self.chatbot.orientar(texto))
            ctx["orientacion"]["origen"] = "texto"
            return ["orientar", "validar_empaque", "decidir"], ctx

        # d) Foto dudosa sin producto en el texto
        if foto_dudosa:
            return ["pedir_otra_foto"], ctx

        # e) Foto sin descripción: ¿la etiqueta dice qué es?
        if foto_ok:
            if PATRON_PIDE_ETIQUETA.search(norm):
                plan = ["informar_etiqueta"]
            else:
                plan = []
            if prod_etiqueta:
                ctx["orientacion"] = prod_etiqueta
                return plan + ["orientar", "validar_empaque", "decidir"], ctx
            return plan + ["recordar_foto", "preguntar_contenido"], ctx

        # f) Seguimiento: ¿quién valida?
        if intencion == "area_responsable":
            return ["consultar_memoria", "responder_area"], ctx

        # g) "¿qué categoría es este producto?" sin foto ni descripción
        pregunta_por_producto = intencion in ("definicion_categoria", "definicion_subcategoria", "orientar_clasificacion",
                                              "analizar_imagen", "desconocida") or not fuerte
        if PATRON_REFERENCIA.search(norm) and pregunta_por_producto:
            return ["pedir_producto"], ctx

        # h) Orientar sin datos suficientes
        if intencion == "orientar_clasificacion":
            ctx["orientacion"] = dict(self.chatbot.orientar(texto))
            ctx["orientacion"]["origen"] = "texto"
            return ["orientar", "decidir"], ctx

        if intencion == "desconocida":
            return ["registrar_consulta", "sugerir_intenciones"], ctx
        return ["delegar_chatbot"], ctx

    def _ejecutar(self, plan, ctx, texto, intencion, confianza, top3, imagen, etiqueta, estado, traza, paso, t0):
        accion, partes = "INFORMAR", []
        orientacion = ctx.get("orientacion")
        empaque = ctx.get("empaque")
        alertas: list[str] = []
        for tarea in plan:
            t = time.perf_counter()
            if tarea == "pedir_otra_foto":
                accion = "PREGUNTAR"
                partes.append(f"La foto no es concluyente ({imagen['empaque']} con {imagen['confianza']:.0%}). "
                              "Toma otra con el producto completo, de frente y con buena luz, "
                              "o descríbeme el contenido (por ejemplo, 'refresco sabor naranja').")
                paso("deliberativa", "decisión", "imagen bajo umbral y sin descripción -> pedir otra foto", t)
            elif tarea == "avisar_foto_dudosa":
                partes.append(f"La foto no es concluyente ({imagen['empaque']} con {imagen['confianza']:.0%}), "
                              "así que me baso en tu descripción.")
                paso("deliberativa", "decisión", "foto dudosa: se orienta solo con el texto", t)
            elif tarea == "informar_etiqueta":
                partes.append(f"En la etiqueta alcancé a leer: '{etiqueta}'." if etiqueta
                              else "No pude leer texto claro en la etiqueta.")
                paso("deliberativa", "lector de etiqueta (OCR)", "se informa el texto leído", t)
            elif tarea == "orientar":
                paso("deliberativa", "base de conocimiento",
                     f"origen={orientacion.get('origen')} estado={orientacion.get('estado')} "
                     f"categoria={orientacion.get('categoria')} reglas={orientacion.get('reglas')}", t)
            elif tarea == "contrastar_etiqueta":
                et = ctx.get("etiqueta_ctx")
                if et and et.get("estado") == "recomendacion" and orientacion.get("estado") == "recomendacion":
                    if et.get("categoria") != orientacion.get("categoria"):
                        alertas.append(f"La etiqueta parece decir '{et.get('marca') or etiqueta}', que corresponde a "
                                       f"{et.get('categoria')} / {et.get('subcategoria')}, y no coincide con tu descripción.")
                        detalle = "CONTRADICCIÓN texto vs etiqueta"
                    else:
                        orientacion["confirmado_por_etiqueta"] = True
                        detalle = "la etiqueta confirma la descripción"
                else:
                    detalle = "sin etiqueta que contrastar"
                paso("deliberativa", "validación cruzada (etiqueta)", detalle, t)
            elif tarea == "validar_empaque":
                cat = orientacion.get("categoria") if orientacion.get("estado") == "recomendacion" else None
                if empaque and cat:
                    ok = cat in self.empaque_compatible.get(empaque["empaque"], set())
                    orientacion["empaque"] = empaque["empaque"]
                    orientacion["empaque_coherente"] = ok
                    if not ok:
                        aviso = "El empaque detectado no es habitual para esa Categoría."
                        if orientacion.get("origen") == "etiqueta":
                            aviso += " Como la marca se leyó en la etiqueta, también es posible que la foto se haya clasificado mal."
                        alertas.append(aviso)
                    detalle = f"{empaque['empaque']} vs {cat}: {'coherente' if ok else 'INCOHERENTE'}"
                else:
                    detalle = "sin empaque o sin Categoría que validar"
                paso("deliberativa", "validación cruzada (empaque)", detalle, t)
            elif tarea == "decidir":
                accion, texto_dec = self._decidir(orientacion, empaque, alertas)
                partes.append(texto_dec)
                if accion.startswith("RECOMENDAR"):
                    estado.ultima_orientacion = orientacion
                    estado.esperando_contenido = False
                    estado.empaque_pendiente = estado.etiqueta_pendiente = None   # la memoria no se "pega"
                elif accion == "PREGUNTAR":
                    estado.esperando_contenido = True
                    if imagen and imagen["concluyente"]:
                        estado.empaque_pendiente, estado.etiqueta_pendiente = imagen, etiqueta
                paso("deliberativa", "decisión", f"acción={accion}", t)
            elif tarea == "agregar_area":
                partes.append("La revisión previa la hace Datos Centrales y la validación final Gobierno de Datos.")
                paso("deliberativa", "decisión", "se agrega el área responsable", t)
            elif tarea == "recordar_foto":
                estado.esperando_contenido = True
                estado.empaque_pendiente, estado.etiqueta_pendiente = imagen, etiqueta
                paso("deliberativa", "memoria", f"foto guardada en espera de descripción: {imagen['empaque']}", t)
            elif tarea == "preguntar_contenido":
                accion = "PREGUNTAR"
                habituales = ", ".join(sorted(self.empaque_compatible.get(imagen["empaque"], [])))
                leido = f" En la etiqueta leí '{etiqueta}', pero no reconozco una marca del estándar." if etiqueta else ""
                partes.append(f"La imagen parece mostrar una {imagen['empaque']} (confianza {imagen['confianza']:.0%}).{leido} "
                              "El empaque por sí solo no define la Categoría. ¿Qué contiene el producto? "
                              f"En {imagen['empaque']} lo habitual es: {habituales}.")
                paso("deliberativa", "decisión", "falta contenido -> preguntar con sugerencias", t)
            elif tarea == "consultar_memoria":
                paso("deliberativa", "memoria",
                     "orientación previa encontrada" if estado.ultima_orientacion else "sin orientación previa", t)
            elif tarea == "responder_area":
                o = estado.ultima_orientacion
                if o:
                    partes.append(f"Para la orientación anterior ({o.get('categoria')} / {o.get('subcategoria', '-')}), "
                                  "la revisión previa la hace Datos Centrales y la validación final Gobierno de Datos.")
                else:
                    partes.append("La revisión previa la hace Datos Centrales y la validación final Gobierno de Datos. "
                                  "Si me dices el producto, te doy también la orientación de Categoría.")
                paso("deliberativa", "decisión", f"acción={accion}", t)
            elif tarea == "pedir_producto":
                accion = "PREGUNTAR"
                partes.append("Con gusto. Para orientarte necesito saber de qué producto se trata: "
                              "descríbeme su contenido (por ejemplo, 'agua mineral con sabor'), dime la marca "
                              "o adjunta una foto del empaque.")
                estado.esperando_contenido = True
                paso("deliberativa", "decisión", "consulta sobre 'este producto' sin datos -> pedir el producto", t)
            elif tarea == "registrar_consulta":
                paso("deliberativa", "registro", "consulta no reconocida registrada (texto enmascarado)", t)
            elif tarea == "sugerir_intenciones":
                accion = "PREGUNTAR"
                opciones = [SUGERENCIAS_INTENCION[i] for i, _ in (top3 or []) if i in SUGERENCIAS_INTENCION][:2]
                if opciones:
                    partes.append("No estoy seguro de haber entendido. ¿Quieres " + " o ".join(opciones) + "?")
                else:
                    partes.append("No entendí bien tu consulta. ¿Me la puedes decir de otra forma? "
                                  "Ejemplo: 'clasifica agua mineral con sabor'.")
                paso("deliberativa", "decisión", "confianza baja -> ofrecer opciones", t)
            elif tarea == "delegar_chatbot":
                r = self.chatbot.responder(texto, None)
                partes.append(r.get("texto", ""))
                paso("deliberativa", "chatbot NLP", f"respuesta directa para '{intencion}'", t)
        return self._salida(accion, " ".join(p for p in partes if p), intencion, confianza,
                            imagen, orientacion, traza, t0, top3, etiqueta)

    def _decidir(self, orientacion, empaque, alertas):
        o = orientacion or {}
        estado = o.get("estado")
        motivo = o.get("motivo") or ""
        if estado == "falta_informacion":
            sugerencia = "por ejemplo 'refresco sabor naranja'"
            if empaque:
                habituales = ", ".join(sorted(self.empaque_compatible.get(empaque["empaque"], [])))
                sugerencia = f"en {empaque['empaque']} lo habitual es: {habituales}"
            return "PREGUNTAR", f"{motivo} Describe el contenido o la marca ({sugerencia})."
        if estado != "recomendacion":
            opciones = o.get("opciones") or []
            detalle = "; ".join(f"{c} / {s}" for c, s in opciones)
            texto = "Me abstengo: " + (f"la descripción encaja en varias opciones ({detalle})." if detalle
                                       else (motivo or "la descripción no alcanza para orientar."))
            return "ESCALAR", texto + " Escala el caso a Gobierno de Datos."
        reglas = o.get("reglas") or "-"
        if isinstance(reglas, (list, tuple)):
            reglas = ", ".join(reglas)
        base = (f"Orientación: Categoría '{o.get('categoria')}', Subcategoría '{o.get('subcategoria', '-')}' "
                f"({reglas}; {o.get('fuente', FUENTE_DEFAULT)}).")
        if o.get("origen") == "etiqueta":
            base = f"Leí la marca en la etiqueta. {base} Confirma el contenido."
        elif o.get("por_marca"):
            base += " Se infirió por la marca; confirma el contenido."
        if o.get("confirmado_por_etiqueta"):
            base += " La etiqueta de la foto lo confirma."
        if empaque:
            base = f"La imagen parece mostrar una {empaque['empaque']} (confianza {empaque['confianza']:.0%}). " + base
        if alertas:
            return "RECOMENDAR_CON_ALERTA", (base + " " + " ".join(alertas) +
                                              " Se recomienda revisión de Gobierno de Datos. " + DESCARGO)
        return "RECOMENDAR", base + " " + DESCARGO

    @staticmethod
    def _salida(accion, texto, intencion, confianza, imagen, orientacion, traza, t0, top3=None, etiqueta=None):
        return {
            "accion": accion,
            "respuesta": texto,
            "intencion": intencion,
            "confianza_intencion": round(float(confianza), 4),
            "top3": [(i, round(float(p), 4)) for i, p in (top3 or [])],
            "imagen": imagen,
            "etiqueta": etiqueta,
            "orientacion": orientacion,
            "traza": traza,
            "latencia_ms": round((time.perf_counter() - t0) * 1000, 1),
            "version_agente": VERSION_AGENTE,
        }
