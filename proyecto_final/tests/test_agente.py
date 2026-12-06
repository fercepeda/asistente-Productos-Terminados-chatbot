"""Pruebas unitarias del agente con dobles (fakes) del chatbot y del clasificador visual.
Ejecutar:  python -m pytest -q tests/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agente.agente_pt import AgentePT  # noqa: E402

REGLAS = {
    "cerveza": {"estado": "recomendacion", "categoria": "Cerveza", "subcategoria": "Lager", "reglas": ["R20"]},
    "agua mineral con sabor": {"estado": "recomendacion", "categoria": "Agua", "subcategoria": "Mineral Saborizada", "reglas": ["R02"]},
    "papas": {"estado": "recomendacion", "categoria": "Botanas", "subcategoria": "Frituras", "reglas": ["R25"]},
    "refresco sabor naranja": {"estado": "recomendacion", "categoria": "Refrescos", "subcategoria": "Sabores", "reglas": ["R17"]},
}


class ChatbotFalso:
    def detectar_intencion(self, texto):
        t = texto.lower()
        if "clasifica" in t or "refresco" in t:
            return "orientar_clasificacion", 0.9, [("orientar_clasificacion", 0.9)]
        if "área" in t or "area" in t:
            return "area_responsable", 0.8, [("area_responsable", 0.8)]
        if "hola" in t:
            return "saludo", 0.95, [("saludo", 0.95)]
        return "ayuda", 0.2, [("ayuda", 0.2)]

    def orientar(self, texto):
        for clave, o in REGLAS.items():
            if clave in texto.lower():
                return dict(o)
        return {"estado": "abstencion", "opciones": [("Refrescos", "Colas Negras"), ("Refrescos", "Sabores")],
                "motivo": "La descripción coincide con más de una clasificación."}

    def responder(self, texto, ruta=None):
        return {"texto": "Hola. Soy el Asistente PT."}


def vision_falsa(ruta):
    empaque, conf = ruta.split("_")
    return empaque, float(conf)          # igual que crear_clasificador(): (clase, confianza)


def agente():
    return AgentePT(ChatbotFalso(), vision_falsa)


def test_reflejo_sistema_productivo():
    r = agente().procesar("aprueba mi solicitud en EBX")
    assert r["accion"] == "ABSTENER" and r["traza"][-1]["capa"] == "reactiva"

def test_reflejo_autoriza_alta():
    assert agente().procesar("autoriza el alta en EBX")["accion"] == "ABSTENER"

def test_entrada_vacia():
    assert agente().procesar("")["accion"] == "PREGUNTAR"

def test_recomendacion_coherente():
    r = agente().procesar("clasifica agua mineral con sabor", "botella_0.95")
    assert r["accion"] == "RECOMENDAR" and r["orientacion"]["empaque_coherente"]
    assert "R02" in r["respuesta"]

def test_alerta_empaque_incoherente():
    assert agente().procesar("clasifica una cerveza", "bolsa_0.97")["accion"] == "RECOMENDAR_CON_ALERTA"

def test_imagen_no_concluyente():
    assert agente().procesar("clasifica una cerveza", "lata_0.40")["accion"] == "PREGUNTAR"

def test_memoria_area_responsable():
    a = agente()
    a.procesar("clasifica una cerveza", None, "s1")
    assert "Cerveza" in a.procesar("¿cuál sería el área?", None, "s1")["respuesta"]

def test_area_sin_memoria():
    assert agente().procesar("¿cuál sería el área?", None, "nueva")["accion"] == "PREGUNTAR"

def test_foto_y_luego_descripcion_usa_empaque_recordado():
    a = agente()
    assert a.procesar("", "bolsa_0.9", "s2")["accion"] == "PREGUNTAR"
    assert a.procesar("refresco sabor naranja", None, "s2")["accion"] == "RECOMENDAR_CON_ALERTA"

def test_baja_confianza_pide_reformular():
    assert agente().procesar("blablabla")["accion"] == "PREGUNTAR"

def test_abstencion_por_ambiguedad():
    assert agente().procesar("clasifica refresco cola con jugo")["accion"] == "ESCALAR"

def test_enmascara_datos():
    r = agente().procesar("hola mi correo es fer@arca.com y mi tel 8112345678")
    assert r["accion"] == "INFORMAR" and "fer@arca.com" not in r["traza"][0]["detalle"]

def test_sesiones_independientes():
    a = agente()
    a.procesar("clasifica una cerveza", None, "A")
    assert a.procesar("¿cuál sería el área?", None, "B")["accion"] == "PREGUNTAR"

def test_degradado_sin_vision():
    r = AgentePT(ChatbotFalso(), None).procesar("clasifica una cerveza", "x.jpg")
    assert r["accion"] == "RECOMENDAR"
    assert any("degradado" in p["detalle"] for p in r["traza"])

def test_pregunta_quien_da_de_alta_no_es_reflejo():
    r = agente().procesar("¿quién da de alta el material?")
    assert r["traza"][1]["detalle"] == "sin reflejos activados"
