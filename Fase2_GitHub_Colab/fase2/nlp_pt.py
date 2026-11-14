"""Preprocesamiento de texto del Asistente PT.

Aquí viven las cuatro técnicas de PLN que usa el clasificador de intenciones:
normalización, tokenización, eliminación de stopwords y stemming. Las dejamos
en funciones separadas para poder mostrar cada paso por separado en el
reporte y en el notebook.
"""

import re
import unicodedata

from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer

# Lista de stopwords en español basada en la lista de NLTK. Quitamos a propósito
# palabras como "qué", "cómo", "quién", "no" o "dónde": en un chatbot sí cambian
# la intención ("¿qué es?" no es lo mismo que "¿quién valida?").
PALABRAS_PROTEGIDAS = {
    "que", "como", "quien", "quienes", "donde", "cual", "cuales", "cuanto",
    "cuantos", "cuantas", "no", "sin", "con", "nuevo", "nueva",
}

STOPWORDS_BASE = {
    "de", "la", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un",
    "para", "una", "su", "al", "lo", "es", "mas", "pero", "sus", "le", "ya",
    "o", "este", "si", "porque", "esta", "entre", "cuando", "muy", "sobre",
    "tambien", "me", "hasta", "hay", "desde", "todo", "nos", "durante",
    "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante",
    "ellos", "e", "esto", "mi", "antes", "algunos", "unos", "yo", "otro",
    "otras", "otra", "el", "tanto", "esa", "estos", "mucho", "quienes",
    "nada", "muchos", "sea", "poco", "ella", "estar", "estas", "algunas",
    "algo", "nosotros", "mis", "tu", "te", "ti", "tus", "ellas", "nosotras",
    "vosotros", "os", "mio", "mia", "tuyo", "tuya", "suyo", "suya", "nuestro",
    "esos", "esas", "estoy", "estas", "esta", "estamos", "estan", "fue",
    "era", "ser", "soy", "eres", "somos", "son", "he", "has", "ha", "hemos",
    "han", "tengo", "tienes", "tiene", "tenemos", "tienen", "puedo", "puedes",
    "puede", "oye", "oiga", "favor", "disculpa", "pregunta", "seria", "ahi",
}

STOPWORDS_ES = STOPWORDS_BASE - PALABRAS_PROTEGIDAS

_tokenizador = RegexpTokenizer(r"[a-zñ0-9]+")
_stemmer = SnowballStemmer("spanish")


def normalizar(texto):
    """Minúsculas, sin acentos (conservando la ñ), sin signos ni espacios extra."""
    texto = str(texto).lower()
    texto = texto.replace("ñ", "__enie__")
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = texto.replace("__enie__", "ñ")
    texto = re.sub(r"[^a-zñ0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar(texto_normalizado):
    """Parte el texto en palabras con un tokenizador de expresiones regulares."""
    return _tokenizador.tokenize(texto_normalizado)


def quitar_stopwords(tokens):
    """Elimina palabras vacías sin tocar las palabras interrogativas."""
    return [t for t in tokens if t not in STOPWORDS_ES]


def aplicar_stemming(tokens):
    """Reduce cada palabra a su raíz con el stemmer Snowball para español."""
    return [_stemmer.stem(t) for t in tokens]


def preprocesar(texto):
    """Pipeline completo: normalizar, tokenizar, quitar stopwords y stemming."""
    return aplicar_stemming(quitar_stopwords(tokenizar(normalizar(texto))))


def texto_preprocesado(texto):
    """Devuelve las raíces unidas por espacio, útil para vectorizar caracteres."""
    return " ".join(preprocesar(texto))


def mostrar_pasos(texto):
    """Regresa cada etapa del pipeline para documentarla en el reporte."""
    normal = normalizar(texto)
    tokens = tokenizar(normal)
    sin_stop = quitar_stopwords(tokens)
    raices = aplicar_stemming(sin_stop)
    return {
        "original": texto,
        "normalizado": normal,
        "tokens": tokens,
        "sin_stopwords": sin_stop,
        "stemming": raices,
    }


def analizador_palabras(texto):
    """Raíces individuales y pares de raíces consecutivas (unigramas y bigramas)."""
    raices = preprocesar(texto)
    bigramas = [f"{a}_{b}" for a, b in zip(raices, raices[1:])]
    return raices + bigramas
