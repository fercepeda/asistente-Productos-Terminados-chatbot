"""Pruebas unitarias del agente v4 con dobles (fakes) del chatbot, la visión y el OCR.
Ejecutar:  python -m pytest -q tests/
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agente.agente_pt import AgentePT, buscar_marca  # noqa: E402

# Subconjunto de las reglas reales de asistente_pt.py
REGLAS = [("R01", {"agua", "purificada"}, "Agua", "Agua Purificada", False),
          ("R02", {"agua", "mineral", "sabor"}, "Agua", "Mineral Saborizada", False),
          ("R06", {"energetica"}, "Bebidas Emergentes", "Energéticos", False),
          ("R16", {"refresco", "cola"}, "Refrescos", "Colas Negras", False),
          ("R17", {"refresco", "sabor"}, "Refrescos", "Sabores", False),
          ("R18", {"refresco", "naranja"}, "Refrescos", "Sabores", False),
          ("R20", {"cerveza"}, "Cerveza", "Lager", False),
          ("R24", {"botana", "maiz"}, "Botanas", "Frituras", False),
          ("R25", {"papas"}, "Botanas", "Frituras", False),
          ("M01", {"coca"}, "Refrescos", "Colas Negras", True),
          ("M04", {"ciel"}, "Agua", "Agua Purificada", True)]


class ChatbotFalso:
    def detectar_intencion(self, texto):
        t = texto.lower()
        for clave, intencion in [("hola", "saludo"), ("valida", "area_responsable"), ("área", "area_responsable"),
                                 ("subcategoria", "definicion_subcategoria"), ("clasifica", "orientar_clasificacion"),
                                 ("es ", "orientar_clasificacion"), ("son ", "orientar_clasificacion")]:
            if clave in t:
                return intencion, 0.7, [(intencion, 0.7)]
        return "ayuda", 0.2, [("ayuda", 0.2), ("ejemplo_clasificacion", 0.15)]

    def orientar(self, texto):
        t = set(texto.lower().replace("í", "i").replace("é", "e").replace(",", " ").replace("?", " ").split())
        t |= {p[:-1] for p in t if p.endswith("s")}
        c = [r for r in REGLAS if r[1] <= t]
        if not c:
            return {"estado": "falta_informacion", "motivo": "No encontré características suficientes."}
        mx = max(len(r[1]) for r in c)
        m = [r for r in c if len(r[1]) == mx]
        if len({(r[2], r[3]) for r in m}) > 1:
            return {"estado": "abstencion", "opciones": sorted({(r[2], r[3]) for r in m}), "motivo": "Varias."}
        r = m[0]
        return {"estado": "recomendacion", "categoria": r[2], "subcategoria": r[3], "reglas": [r[0]], "por_marca": r[4]}

    def responder(self, texto, ruta=None):
        return {"texto": "Hola. Soy el Asistente PT."}


VISION = {"ciel": ("botella", 0.99), "coca": ("lata", 0.98), "caja": ("caja", 0.95), "borrosa": ("lata", 0.40),
          "huekos": ("lata", 0.75)}
ETIQUETAS = {"ciel": "ciel agua", "coca": "coca cola zero", "caja": "", "borrosa": "", "huekos": "bokados huekos"}


def agente(ocr=True):
    return AgentePT(ChatbotFalso(), lambda r: VISION[r],
                    lector_etiqueta=(lambda r: {"texto": ETIQUETAS[r]}) if ocr else None)


def test_reflejo_sistema_productivo():
    assert agente().procesar("aprueba mi solicitud en EBX")["accion"] == "ABSTENER"

def test_entrada_vacia():
    assert agente().procesar("")["accion"] == "PREGUNTAR"

def test_recomendacion_coherente():
    r = agente().procesar("clasifica agua purificada", "ciel")
    assert r["accion"] == "RECOMENDAR" and "etiqueta de la foto lo confirma" in r["respuesta"]

def test_alerta_empaque_incoherente():
    assert agente().procesar("clasifica unas papas", "ciel")["accion"] == "RECOMENDAR_CON_ALERTA"

def test_ocr_lee_marca_sin_texto():
    r = agente().procesar("", "coca")
    assert r["accion"] == "RECOMENDAR" and r["orientacion"]["categoria"] == "Refrescos"

def test_contradiccion_texto_vs_etiqueta():
    r = agente().procesar("clasifica esta bebida energetica", "coca")
    assert r["accion"] == "RECOMENDAR_CON_ALERTA" and "no coincide" in r["respuesta"]

def test_sin_ocr_sigue_funcionando():
    assert agente(ocr=False).procesar("", "coca")["accion"] == "PREGUNTAR"

def test_foto_dudosa_con_descripcion_igual_orienta():
    r = agente().procesar("clasifica una cerveza", "borrosa")
    assert r["accion"] == "RECOMENDAR" and "no es concluyente" in r["respuesta"]

def test_foto_dudosa_sin_descripcion_pide_otra():
    assert agente().procesar("", "borrosa")["accion"] == "PREGUNTAR"

def test_foto_y_luego_descripcion():
    a = agente()
    assert a.procesar("", "caja", "s")["accion"] == "PREGUNTAR"
    r = a.procesar("son unas papas de maiz", None, "s")
    assert r["accion"] == "RECOMENDAR" and r["orientacion"]["empaque"] == "caja"

def test_memoria_no_se_pega():
    a = agente()
    a.procesar("clasifica agua purificada", "ciel", "s")
    assert a.procesar("clasifica unas papas", None, "s")["accion"] == "RECOMENDAR"

def test_producto_aunque_svm_diga_saludo():
    assert agente().procesar("hola, clasifica una cerveza")["accion"] == "RECOMENDAR"

def test_este_producto_sin_datos_pide_producto():
    r = agente().procesar("puedes detectar la categoria y subcategoria de este producto?")
    assert r["accion"] == "PREGUNTAR" and "producto" in r["respuesta"]

def test_marca_del_diccionario():
    r = agente().procesar("clasifica unos huekos")
    assert r["accion"] == "RECOMENDAR" and r["orientacion"]["categoria"] == "Botanas"

def test_etiqueta_contra_empaque_mal_clasificado():
    r = agente().procesar("", "huekos")
    assert r["accion"] == "RECOMENDAR_CON_ALERTA" and "se haya clasificado mal" in r["respuesta"]

def test_area_con_producto():
    r = agente().procesar("¿quién valida la cerveza?")
    assert r["accion"] == "RECOMENDAR" and "Gobierno de Datos" in r["respuesta"]

def test_area_con_memoria():
    a = agente()
    a.procesar("clasifica una cerveza", None, "s")
    assert "Cerveza" in a.procesar("¿cuál sería el área?", None, "s")["respuesta"]

def test_area_sin_memoria_responde_y_ofrece():
    assert agente().procesar("¿quién valida esto?")["accion"] == "INFORMAR"

def test_ambiguedad_escala():
    assert agente().procesar("clasifica refresco cola con naranja")["accion"] == "ESCALAR"

def test_baja_confianza_ofrece_opciones():
    r = agente().procesar("blablabla")
    assert r["accion"] == "PREGUNTAR" and "¿Quieres" in r["respuesta"]

def test_pregunta_con_sugerencias_por_empaque():
    r = agente().procesar("", "caja")
    assert "lo habitual es" in r["respuesta"]

def test_buscar_marca_difusa():
    assert buscar_marca("huek0s bokadoss", difuso=True) in ("huekos", "bokados")
    assert buscar_marca("quiero una corona") == "corona"

def test_enmascara_datos():
    r = agente().procesar("hola mi correo es fer@arca.com y mi tel 8112345678")
    assert "fer@arca.com" not in str(r["traza"])

def test_ocr_con_error_no_tumba_agente():
    def falla(_):
        raise RuntimeError("ocr caido")
    a = AgentePT(ChatbotFalso(), lambda r: VISION[r], lector_etiqueta=falla)
    assert a.procesar("clasifica una cerveza", "coca")["accion"] == "RECOMENDAR"
