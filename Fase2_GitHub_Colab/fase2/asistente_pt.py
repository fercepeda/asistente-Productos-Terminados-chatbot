"""Asistente PT - versión 2 (multimodal).

Une tres piezas:
1. Clasificador de intenciones (TF-IDF + SVM lineal) entrenado con el dataset.
2. Reglas trazables de Categoría y Subcategoría basadas en el estándar
   AC-GL-DS2010 Categoría y Subcategoría PT.
3. Un clasificador visual opcional (EfficientNetB0) que reconoce el tipo de
   empaque: botella, lata, caja o bolsa.

El asistente nunca aprueba ni registra nada en sistemas productivos. Cuando la
información no alcanza o hay conflicto, se abstiene y canaliza a Gobierno de
Datos.
"""

import difflib
import json
import random
import re
import uuid
from datetime import datetime
from pathlib import Path

import joblib

from nlp_pt import normalizar, tokenizar

FUENTE = "Estándar de datos AC-GL-DS2010 Categoría y Subcategoría PT (versión 28-02-2025)"
UMBRAL_INTENCION = 0.40
UMBRAL_IMAGEN = 0.60

# Cada regla dice qué palabras deben aparecer, a qué Categoría y Subcategoría
# lleva, qué tan específica es y de dónde sale. Las de tipo "marca" son una
# inferencia comercial y siempre piden confirmación.
REGLAS = [
    ("R01", {"agua", "purificada"}, "Agua", "Agua Purificada", "descripcion"),
    ("R02", {"agua", "mineral", "sabor"}, "Agua", "Mineral Saborizada", "descripcion"),
    ("R03", {"agua", "mineral"}, "Agua", "Agua Mineral", "descripcion"),
    ("R04", {"agua", "gas"}, "Agua", "Agua Mineral", "descripcion"),
    ("R05", {"agua", "saborizada"}, "Agua", "Agua Saborizada", "descripcion"),
    ("R06", {"energetica"}, "Bebidas Emergentes", "Energéticos", "descripcion"),
    ("R07", {"energetico"}, "Bebidas Emergentes", "Energéticos", "descripcion"),
    ("R08", {"energizante"}, "Bebidas Emergentes", "Energéticos", "descripcion"),
    ("R09", {"electrolitos"}, "Bebidas Emergentes", "Bebidas con Electrolitos", "descripcion"),
    ("R10", {"isotonica"}, "Bebidas Emergentes", "Isotónicos", "descripcion"),
    ("R11", {"deportiva"}, "Bebidas Emergentes", "Isotónicos", "descripcion"),
    ("R12", {"jugo"}, "Bebidas Emergentes", "Jugos & Néctares", "descripcion"),
    ("R13", {"nectar"}, "Bebidas Emergentes", "Jugos & Néctares", "descripcion"),
    ("R14", {"te", "listo"}, "Bebidas Emergentes", "Té Listo para Beber", "descripcion"),
    ("R15", {"te", "helado"}, "Bebidas Emergentes", "Té Listo para Beber", "descripcion"),
    ("R16", {"refresco", "cola"}, "Refrescos", "Colas Negras", "descripcion"),
    ("R17", {"refresco", "sabor"}, "Refrescos", "Sabores", "descripcion"),
    ("R18", {"refresco", "naranja"}, "Refrescos", "Sabores", "descripcion"),
    ("R19", {"refresco", "toronja"}, "Refrescos", "Sabores", "descripcion"),
    ("R20", {"cerveza"}, "Cerveza", "Lager", "descripcion"),
    ("R21", {"hard", "seltzer"}, "Fabs", "Hard Seltzer", "descripcion"),
    ("R22", {"tequila"}, "Licores", "Tequila", "descripcion"),
    ("R23", {"vodka"}, "Licores", "Vodka", "descripcion"),
    ("R24", {"botana", "maiz"}, "Botanas", "Frituras", "descripcion"),
    ("R25", {"papas"}, "Botanas", "Frituras", "descripcion"),
    ("R26", {"palomitas"}, "Botanas", "Palomitas de Maíz", "descripcion"),
    ("R27", {"chocolate"}, "Dulces", "Chocolates", "descripcion"),
    ("R28", {"chicle"}, "Dulces", "Chicles", "descripcion"),
    ("R29", {"gomitas"}, "Dulces", "Gomitas", "descripcion"),
    ("R30", {"helado"}, "Helados y Paletas", "Helados", "descripcion"),
    ("R31", {"paleta", "agua"}, "Helados y Paletas", "Paletas de Agua", "descripcion"),
    ("R32", {"paleta", "crema"}, "Helados y Paletas", "Paletas de Crema", "descripcion"),
    ("M01", {"coca"}, "Refrescos", "Colas Negras", "marca"),
    ("M02", {"monster"}, "Bebidas Emergentes", "Energéticos", "marca"),
    ("M03", {"topo", "chico"}, "Agua", "Agua Mineral", "marca"),
    ("M04", {"ciel"}, "Agua", "Agua Purificada", "marca"),
    ("M05", {"powerade"}, "Bebidas Emergentes", "Isotónicos", "marca"),
    ("M06", {"del", "valle"}, "Bebidas Emergentes", "Jugos & Néctares", "marca"),
    ("M07", {"fanta"}, "Refrescos", "Sabores", "marca"),
]

# Palabras que solo dicen el empaque, no el contenido.
PALABRAS_EMPAQUE = {"botella", "lata", "caja", "bolsa", "envase", "empaque", "producto"}
PALABRAS_MIXTO = {"combo", "pack", "surtido", "kit", "mixto", "bundle", "variado", "variada"}
VOCABULARIO = sorted({p for _, claves, *_ in REGLAS for p in claves})

EMPAQUE_COMPATIBLE = {
    "botella": {"Agua", "Refrescos", "Bebidas Emergentes", "Cerveza", "Licores", "Fabs"},
    "lata": {"Refrescos", "Bebidas Emergentes", "Cerveza", "Fabs", "Agua"},
    "caja": {"Bebidas Emergentes", "Dulces", "Botanas", "Helados y Paletas", "Mixto / Surtido"},
    "bolsa": {"Botanas", "Dulces", "Helados y Paletas", "Agua"},
}


def corregir_palabra(palabra):
    """Corrige errores leves comparando contra el vocabulario de las reglas."""
    # Solo corregimos palabras largas para no convertir "como" en "combo".
    if palabra in VOCABULARIO or len(palabra) < 5:
        return palabra
    parecida = difflib.get_close_matches(palabra, VOCABULARIO, n=1, cutoff=0.82)
    return parecida[0] if parecida else palabra


def extraer_terminos(texto):
    """Tokens normalizados, con corrección leve y algunos plurales a singular."""
    terminos = set()
    for token in tokenizar(normalizar(texto)):
        token = corregir_palabra(token)
        terminos.add(token)
        if token.endswith("s") and token[:-1] in VOCABULARIO:
            terminos.add(token[:-1])
    return terminos


class AsistentePT:
    """Asistente multimodal: intención + reglas trazables + imagen opcional."""

    def __init__(self, ruta_modelo_texto, clasificador_imagen=None,
                 ruta_registro="registro_consultas.json"):
        self.modelo = joblib.load(ruta_modelo_texto)
        self.clasificar_imagen = clasificador_imagen
        self.ruta_registro = Path(ruta_registro)
        self.sesion = uuid.uuid4().hex[:8]
        # Memoria corta para preguntas de seguimiento ("¿y quién lo valida?").
        self.contexto = {"ultima_intencion": None, "ultima_clasificacion": None,
                         "ultimo_empaque": None}
        self.estadisticas = {"mensajes": 0, "intenciones": {}, "abstenciones": 0}

    # ---------- Texto ----------
    def detectar_intencion(self, texto):
        """Predice la intención y su probabilidad con el modelo entrenado."""
        probabilidades = self.modelo.predict_proba([texto])[0]
        clases = self.modelo.classes_
        orden = probabilidades.argsort()[::-1]
        return clases[orden[0]], float(probabilidades[orden[0]]), [
            (clases[i], float(probabilidades[i])) for i in orden[:3]
        ]

    def orientar(self, texto):
        """Aplica las reglas y decide si recomienda, pregunta o se abstiene."""
        terminos = extraer_terminos(texto)
        if terminos & PALABRAS_MIXTO:
            return {"estado": "recomendacion", "categoria": "Mixto / Surtido",
                    "subcategoria": "Mixto / Surtido", "reglas": ["R-MIX"],
                    "motivo": "El producto agrupa componentes; aplica la regla de productos mixtos."}
        candidatos = [r for r in REGLAS if r[1] <= terminos]
        if not candidatos:
            if terminos & PALABRAS_EMPAQUE:
                return {"estado": "falta_informacion",
                        "motivo": "Solo se mencionó el empaque; falta saber el contenido del producto."}
            return {"estado": "falta_informacion",
                    "motivo": "No encontré características suficientes para orientar la clasificación."}
        # Nos quedamos con las reglas más específicas (más palabras que coinciden).
        maximo = max(len(r[1]) for r in candidatos)
        mejores = [r for r in candidatos if len(r[1]) == maximo]
        opciones = {(r[2], r[3]) for r in mejores}
        if len(opciones) > 1:
            return {"estado": "abstencion", "opciones": sorted(opciones),
                    "reglas": [r[0] for r in mejores],
                    "motivo": "La descripción coincide con más de una clasificación."}
        regla = mejores[0]
        return {"estado": "recomendacion", "categoria": regla[2], "subcategoria": regla[3],
                "reglas": [r[0] for r in mejores], "por_marca": regla[4] == "marca",
                "motivo": f"Coinciden los términos {sorted(regla[1])} de la regla {regla[0]}."}

    # ---------- Imagen ----------
    def analizar_imagen(self, ruta_imagen):
        """Usa el modelo visual, si está disponible, para identificar el empaque."""
        if self.clasificar_imagen is None or ruta_imagen is None:
            return None
        clase, confianza = self.clasificar_imagen(ruta_imagen)
        return {"empaque": clase, "confianza": float(confianza)}

    # ---------- Integración ----------
    def responder(self, texto, ruta_imagen=None):
        """Procesa texto (e imagen opcional) y comunica un resultado conjunto."""
        self.estadisticas["mensajes"] += 1
        intencion, confianza, top3 = self.detectar_intencion(texto)
        if confianza < UMBRAL_INTENCION:
            intencion = "desconocida"
        self.estadisticas["intenciones"][intencion] = self.estadisticas["intenciones"].get(intencion, 0) + 1
        imagen = self.analizar_imagen(ruta_imagen)
        if imagen is not None and intencion not in ("orientar_clasificacion", "analizar_imagen"):
            intencion = "analizar_imagen"  # si llega una foto, la interpretamos

        respuesta = self._redactar(intencion, texto, imagen)
        self.contexto["ultima_intencion"] = intencion
        if intencion == "desconocida" or respuesta.get("abstencion"):
            self.estadisticas["abstenciones"] += 1
            self._registrar(texto, intencion, confianza)
        respuesta.update({"intencion": intencion, "confianza_intencion": round(confianza, 3),
                          "top3": [(c, round(p, 3)) for c, p in top3], "imagen": imagen})
        return respuesta

    def _redactar(self, intencion, texto, imagen):
        fijas = {
            "saludo": "Hola. Puedo orientarte sobre Categoría y Subcategoría de Producto Terminado y revisar la foto del empaque.",
            "despedida": "Hasta luego. Recuerda que la decisión final la valida Gobierno de Datos.",
            "agradecimiento": "Con gusto. Si tienes otro producto, descríbelo o comparte su foto.",
            "ayuda": "Puedes preguntar qué es Categoría o Subcategoría, qué datos se necesitan, pedir que clasifique un producto ('clasifica agua mineral con sabor') o compartir una foto del empaque.",
            "definicion_categoria": "La Categoría agrupa Productos Terminados del mismo tipo. Cada producto lleva una sola Categoría (" + FUENTE + ").",
            "definicion_subcategoria": "La Subcategoría es un nivel más detallado dentro de la Categoría y debe ser compatible con ella. Cada producto lleva una sola Subcategoría.",
            "campos_referencia": "Conviene conocer el Subtipo de Material y la descripción del contenido. Marca, extensiones de línea y sabor ayudan como referencia.",
            "valor_nuevo": "Si el valor no existe en el catálogo, se propone como valor nuevo a Gobierno de Datos. El asistente no crea ni aprueba valores.",
            "producto_mixto": "Si el combo trae componentes de distintas Categorías, se orienta a Mixto / Surtido. Si comparten Categoría pero no Subcategoría, la Subcategoría es Mixto / Surtido.",
            "ejemplo_clasificacion": random.choice([
                "Escribe por ejemplo: 'clasifica agua mineral con sabor'. Revisaré 'agua', 'mineral' y 'sabor'.",
                "Prueba con: 'clasifica una bebida energética'. Indica siempre el contenido, no solo el envase.",
            ]),
            "area_responsable": "La validación final corresponde a Gobierno de Datos, dueño del estándar AC-GL-DS2010. Datos Centrales revisa la solicitud antes del alta.",
            "estadisticas": "",
            "fuera_alcance": "Eso queda fuera de mi alcance. No registro, apruebo ni modifico información en sistemas productivos.",
            "desconocida": "No identifiqué bien la consulta. Puedes preguntar '¿qué es una subcategoría?', 'clasifica una bebida energética' o escribir 'ayuda'.",
        }
        if intencion == "estadisticas":
            e = self.estadisticas
            return {"texto": f"Mensajes: {e['mensajes']}. Intenciones: {e['intenciones']}. Abstenciones: {e['abstenciones']}."}
        if intencion == "area_responsable" and self.contexto["ultima_clasificacion"]:
            c = self.contexto["ultima_clasificacion"]
            return {"texto": f"Para la orientación anterior ({c}), la validación corresponde a Gobierno de Datos y la revisión previa a Datos Centrales."}
        if intencion in ("orientar_clasificacion", "analizar_imagen"):
            return self._respuesta_multimodal(texto, imagen)
        return {"texto": fijas[intencion]}

    def _respuesta_multimodal(self, texto, imagen):
        partes, abstencion = [], False
        orientacion = self.orientar(texto)
        if imagen is not None:
            if imagen["confianza"] >= UMBRAL_IMAGEN:
                partes.append(f"La imagen parece mostrar una {imagen['empaque']} (confianza {imagen['confianza']:.0%}).")
                self.contexto["ultimo_empaque"] = imagen["empaque"]
            else:
                partes.append(f"La imagen no es concluyente ({imagen['empaque']} con {imagen['confianza']:.0%}); conviene otra foto.")
            partes.append("El empaque por sí solo no define la Categoría.")
        if orientacion["estado"] == "recomendacion":
            texto_rec = f"Orientación: Categoría '{orientacion['categoria']}', Subcategoría '{orientacion['subcategoria']}' ({', '.join(orientacion['reglas'])}; {FUENTE})."
            if orientacion.get("por_marca"):
                texto_rec += " Se infirió por la marca; confirma el contenido."
            partes.append(texto_rec)
            self.contexto["ultima_clasificacion"] = f"{orientacion['categoria']} / {orientacion['subcategoria']}"
            if imagen and imagen["confianza"] >= UMBRAL_IMAGEN and \
                    orientacion["categoria"] not in EMPAQUE_COMPATIBLE.get(imagen["empaque"], set()):
                partes.append("El empaque detectado no es habitual para esa Categoría; se recomienda revisión de Gobierno de Datos.")
                abstencion = True
        elif orientacion["estado"] == "abstencion":
            opciones = "; ".join(f"{c} / {s}" for c, s in orientacion["opciones"])
            partes.append(f"Me abstengo: la descripción encaja en varias opciones ({opciones}). Escala el caso a Gobierno de Datos.")
            abstencion = True
        else:
            partes.append(orientacion["motivo"] + " Describe el contenido, por ejemplo 'refresco sabor naranja'.")
        partes.append("Es una recomendación preliminar; la valida Gobierno de Datos.")
        return {"texto": " ".join(partes), "orientacion": orientacion, "abstencion": abstencion}

    def _registrar(self, texto, intencion, confianza):
        """Guarda la consulta sin datos sensibles para mejorar el dataset."""
        limpio = re.sub(r"\S+@\S+", "[correo]", texto)
        limpio = re.sub(r"\d{5,}", "[numero]", limpio)[:200]
        registros = []
        if self.ruta_registro.exists():
            registros = json.loads(self.ruta_registro.read_text(encoding="utf-8"))
        registros.append({"fecha": datetime.now().isoformat(timespec="seconds"),
                          "sesion": self.sesion, "texto": limpio,
                          "intencion_predicha": intencion, "confianza": round(confianza, 3)})
        self.ruta_registro.write_text(json.dumps(registros, ensure_ascii=False, indent=2), encoding="utf-8")
