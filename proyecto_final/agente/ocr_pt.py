"""
Lector de etiquetas (OCR) del Asistente PT.

Lee el texto impreso en el empaque para que el agente pueda aplicar las reglas por marca
(M01-M07 y el diccionario de marcas del agente). Atiende la retroalimentación del Avance 2:
"profundizar en la implementación de OCR para aprovechar la información de marcas".

Motores, en orden de preferencia:
  1. EasyOCR  (red neuronal CRAFT + CRNN; lee mejor logotipos y texto curvo)
  2. Tesseract (más ligero; lee bien texto impreso recto, mal los logotipos)
Si ninguno está instalado, crear_lector() regresa (None, None) y el agente trabaja sin OCR.

Instalación en Colab:
    !pip install -q easyocr                                    # motor preferido
    !apt-get -qq install -y tesseract-ocr tesseract-ocr-spa    # respaldo
    !pip install -q pytesseract
"""
from __future__ import annotations

import hashlib
import re
import threading
import unicodedata
from collections import OrderedDict

CONF_EASYOCR = 0.40
CONF_TESSERACT = 55
LARGO_MINIMO = 3
MAX_PALABRAS = 40
TAM_CACHE = 64


def _normalizar(p: str) -> str:
    p = unicodedata.normalize("NFD", p.lower())
    p = "".join(c for c in p if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-zñ0-9 ]", " ", p)


def _limpiar(fragmentos: list[tuple[str, float]]) -> dict:
    """Une los fragmentos leídos, quita ruido y conserva el orden por confianza."""
    palabras: "OrderedDict[str, float]" = OrderedDict()
    for txt, conf in sorted(fragmentos, key=lambda x: -x[1]):
        for p in _normalizar(txt).split():
            if len(p) >= LARGO_MINIMO and p.isalpha() and p not in palabras:
                palabras[p] = conf
    lista = list(palabras)[:MAX_PALABRAS]
    # además del texto suelto, se conservan las frases completas (útil para "coca cola", "del valle")
    frases = []
    for t, _ in fragmentos:
        ps = [p for p in _normalizar(t).split() if p.isalpha() and len(p) >= 2]
        if len(ps) >= 2 and any(len(p) >= LARGO_MINIMO for p in ps):
            frases.append(" ".join(ps))
    en_frases = set(" ".join(frases).split())
    texto = " ".join(list(dict.fromkeys(frases)) + [p for p in lista if p not in en_frases])
    return {"texto": texto.strip()[:300], "palabras": lista}


def _con_cache(funcion):
    cache: "OrderedDict[str, dict]" = OrderedDict()
    candado = threading.Lock()

    def leer(ruta: str) -> dict:
        with open(ruta, "rb") as f:
            clave = hashlib.md5(f.read()).hexdigest()
        with candado:
            if clave in cache:
                return cache[clave]
            resultado = funcion(ruta)              # el candado también evita lecturas simultáneas
            cache[clave] = resultado
            if len(cache) > TAM_CACHE:
                cache.popitem(last=False)
            return resultado
    return leer


def _crear_easyocr():
    import easyocr
    try:
        import torch
        gpu = torch.cuda.is_available()
    except ImportError:
        gpu = False
    lector = easyocr.Reader(["es", "en"], gpu=gpu, verbose=False)

    def leer(ruta):
        res = lector.readtext(ruta, detail=1, paragraph=False, rotation_info=[90, 270])
        return _limpiar([(txt, float(conf)) for _, txt, conf in res if float(conf) >= CONF_EASYOCR])
    return leer


def _crear_tesseract():
    import pytesseract
    from PIL import Image, ImageOps
    disponibles = set(pytesseract.get_languages(config=""))
    idiomas = "+".join(l for l in ("spa", "eng") if l in disponibles) or "eng"

    def leer(ruta):
        fragmentos = []
        with Image.open(ruta) as img:
            gris = ImageOps.grayscale(img.convert("RGB"))
            if max(gris.size) < 1200:
                f = 1200 / max(gris.size)
                gris = gris.resize((int(gris.width * f), int(gris.height * f)))
            for base in (gris, ImageOps.invert(gris)):          # texto claro sobre fondo oscuro
                for giro in (0, 90, 270):                        # texto vertical
                    d = pytesseract.image_to_data(base.rotate(giro, expand=True), lang=idiomas,
                                                  config="--psm 11", output_type=pytesseract.Output.DICT)
                    fragmentos += [(t, float(c) / 100) for t, c in zip(d["text"], d["conf"])
                                   if t.strip() and float(c) >= CONF_TESSERACT]
        return _limpiar(fragmentos)
    return leer


def crear_lector(motor: str = "auto"):
    """Regresa (funcion_leer, nombre_motor) o (None, None) si no hay OCR disponible."""
    intentos = {"auto": ("easyocr", "tesseract"), "easyocr": ("easyocr",), "tesseract": ("tesseract",)}[motor]
    for nombre in intentos:
        try:
            funcion = _crear_easyocr() if nombre == "easyocr" else _crear_tesseract()
            return _con_cache(funcion), nombre
        except Exception:  # noqa: BLE001  motor no instalado o sin modelos
            continue
    return None, None
