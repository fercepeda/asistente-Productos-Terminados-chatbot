"""Asistente basado en reglas para orientar la clasificación de Producto Terminado.

El chatbot responde dudas frecuentes sobre Categoría y Subcategoría, ofrece una
orientación preliminar para algunos productos y registra las consultas que todavía
no forman parte de su base de conocimiento.

NOTA: INSTALACIÓN DE NLTK: pip install "nltk>=3.8,<4.0"

"""

import json
import random
import re
import unicodedata
from datetime import datetime
from pathlib import Path

from nltk.tokenize import RegexpTokenizer


# Deja el texto en un formato sencillo para poder comparar las preguntas.
def normalizar(texto: str) -> str:
    texto_normalizado = unicodedata.normalize(
        "NFD",
        texto.lower().strip(),
    )

    # Quita los acentos para reconocer igual "categoría" y "categoria".
    texto_sin_acentos = "".join(
        caracter
        for caracter in texto_normalizado
        if unicodedata.category(caracter) != "Mn"
    )

    # Deja solo los caracteres que necesitamos para revisar el mensaje.
    texto_limpio = re.sub(
        r"[^a-z0-9\s&]",
        " ",
        texto_sin_acentos,
    )

    return re.sub(
        r"\s+",
        " ",
        texto_limpio,
    ).strip()


class AsistenteClasificacionPT:
    """Orienta consultas sobre Categoría y Subcategoría de Producto Terminado."""

    # Prepara lo que el asistente necesita para conversar y responder.
    def __init__(
        self,
        ruta_retroalimentacion="retroalimentacion_chatbot.json",
    ):
        # Estos datos viven solamente mientras la conversación está abierta.
        self.nombre_usuario = None
        self.tema_actual = None
        self.mensajes_usuario = 0
        self.intenciones_detectadas = {}
        self.preguntas_sin_respuesta = []
        self.inicio = datetime.now()

        # Aquí se guardan las preguntas que la asistencia todavía no reconoce.
        self.ruta_retroalimentacion = Path(
            ruta_retroalimentacion
        )

        # Este tokenizador separa las palabras sin pedir descargas adicionales.
        self.tokenizador = RegexpTokenizer(r"\w+")

        # Respuestas cortas para las dudas más comunes.
        self.conocimientos = {
            "definicion_categoria": (
                "La Categoría agrupa Productos Terminados similares por el "
                "tipo de producto al que pertenecen. Cada Producto Terminado "
                "debe tener una sola Categoría."
            ),
            "definicion_subcategoria": (
                "La Subcategoría es una agrupación más detallada dentro de "
                "la Categoría principal. Cada Producto Terminado debe tener "
                "una sola Subcategoría compatible con su Categoría."
            ),
            "campos_referencia": (
                "Para orientar una clasificación conviene conocer el Subtipo "
                "de Material y una descripción del producto. La marca, las "
                "extensiones de línea y el sabor sirven como referencia, pero "
                "la recomendación final debe validarse."
            ),
            "valor_nuevo": (
                "Si la Categoría o Subcategoría no existe en el catálogo, debe "
                "proponerse como valor nuevo para revisión de Gobierno de "
                "Datos. El chatbot no crea ni aprueba valores."
            ),
            "mixto": (
                "Si un combo contiene componentes de distintas Categorías, se "
                "orienta a Categoría Mixto / Surtido. Si comparten Categoría "
                "pero difieren en Subcategoría, la Subcategoría se orienta a "
                "Mixto / Surtido."
            ),
        }

        # Cada regla conecta palabras del usuario con una categoría y subcategoría.
        # Solo incluimos algunos ejemplos representativos, no todo el catálogo.
        self.reglas_clasificacion = [
            ({"agua", "purificada"}, "Agua", "Agua Purificada"),
            (
                {"agua", "mineral", "sabor"},
                "Agua",
                "Mineral Saborizada",
            ),
            ({"agua", "mineral"}, "Agua", "Agua Mineral"),
            ({"agua", "sabor"}, "Agua", "Agua Saborizada"),
            (
                {"energetica"},
                "Bebidas Emergentes",
                "Energéticos",
            ),
            (
                {"energetico"},
                "Bebidas Emergentes",
                "Energéticos",
            ),
            (
                {"electrolitos"},
                "Bebidas Emergentes",
                "Bebidas con Electrolitos",
            ),
            (
                {"isotonica"},
                "Bebidas Emergentes",
                "Isotónicos",
            ),
            (
                {"jugo"},
                "Bebidas Emergentes",
                "Jugos & Néctares",
            ),
            (
                {"nectar"},
                "Bebidas Emergentes",
                "Jugos & Néctares",
            ),
            (
                {"te", "listo"},
                "Bebidas Emergentes",
                "Té Listo para Beber",
            ),
            ({"refresco", "cola"}, "Refrescos", "Colas Negras"),
            ({"refresco", "sabor"}, "Refrescos", "Sabores"),
            ({"cerveza", "lager"}, "Cerveza", "Lager"),
            ({"hard", "seltzer"}, "Fabs", "Hard Seltzer"),
            ({"tequila"}, "Licores", "Tequila"),
            ({"vodka"}, "Licores", "Vodka"),
            ({"botana", "maiz"}, "Botanas", "Frituras"),
            ({"palomitas"}, "Botanas", "Palomitas de Maíz"),
            ({"chocolate"}, "Dulces", "Chocolates"),
            ({"chicle"}, "Dulces", "Chicles"),
            ({"gomita"}, "Dulces", "Gomitas"),
            ({"helado"}, "Helados y Paletas", "Helados"),
            (
                {"paleta", "agua"},
                "Helados y Paletas",
                "Paletas de Agua",
            ),
            (
                {"paleta", "crema"},
                "Helados y Paletas",
                "Paletas de Crema",
            ),
        ]

        # Variamos el saludo para que la conversación no empiece siempre igual.
        self.respuestas_saludo = [
            (
                "Hola. Puedo orientarte sobre Categoría y Subcategoría de "
                "Producto Terminado."
            ),
            (
                "Hola. Describe el producto y te daré una orientación "
                "preliminar."
            ),
            (
                "Hola. Escribe 'ayuda' para conocer las consultas disponibles."
            ),
        ]

        # Estas respuestas hacen más amable una pregunta que no se entendió.
        self.respuestas_no_entendidas = [
            "No logré identificar del todo la consulta, pero con gusto seguimos intentando.",
            "Creo que esa pregunta está fuera de las reglas que conozco por ahora.",
            "Todavía no reconozco esa forma de preguntarlo, aunque puedo orientarte con otros temas.",
            "Esa consulta aún no forma parte de mi base de conocimiento, pero ya quedó registrada.",
        ]

        # Ejemplos que podemos sugerir cuando alguien no sabe cómo preguntar.
        # Ejemplos completos para mostrar cómo escribir una solicitud de clasificación.
        self.ejemplos_clasificacion = [
            (
                "Puedes escribir: 'Clasifica agua mineral con sabor'. "
                "La asistencia revisará las palabras 'agua', 'mineral' y "
                "'sabor' para sugerir Agua / Mineral Saborizada."
            ),
            (
                "Por ejemplo: 'Clasifica una bebida energética'. "
                "Con esa descripción, la asistencia puede sugerir "
                "Bebidas Emergentes / Energéticos."
            ),
            (
                "Otro ejemplo es: 'Clasifica un refresco de cola'. "
                "La asistencia tomará 'refresco' y 'cola' como referencia "
                "para sugerir Refrescos / Colas Negras."
            ),
            (
                "También puedes probar: 'Clasifica una botana de maíz'. "
                "La asistencia usará esas palabras para sugerir "
                "Botanas / Frituras."
            ),
        ]

        self.sugerencias_consulta = [
            "¿Qué es una Categoría?",
            "¿Qué es una Subcategoría?",
            "¿Qué datos necesito para clasificar?",
            "Clasifica una bebida energética.",
            "Clasifica agua mineral con sabor.",
            "Clasifica un refresco de cola.",
            "¿Qué hago si la Subcategoría no existe?",
            "¿Cómo clasifico un combo mixto?",
        ]

        # Recordamos la última sugerencia para no repetirla enseguida.
        self.ultima_respuesta_desconocida = None
        self.ultimas_sugerencias = []

    # Busca pistas en el mensaje para entender qué quiere consultar el usuario.
    def detectar_intencion(self, texto: str) -> str:
        texto_normalizado = normalizar(texto)

        if re.search(
            r"\b(adios|hasta luego|salir|terminar|bye)\b",
            texto_normalizado,
        ):
            return "despedida"

        if re.search(
            r"\b(hola|buenas|buenos dias|buenas tardes|buenas noches)\b",
            texto_normalizado,
        ):
            return "saludo"

        if any(
            expresion in texto_normalizado
            for expresion in [
                "me llamo",
                "mi nombre es",
                "como me llamo",
                "recuerdas mi nombre",
            ]
        ):
            return "nombre"

        if any(
            expresion in texto_normalizado
            for expresion in [
                "ayuda",
                "que puedes hacer",
                "menu",
                "opciones",
            ]
        ):
            return "ayuda"

        if (
            "estadistica" in texto_normalizado
            or "resumen de la conversacion" in texto_normalizado
        ):
            return "estadisticas"

        if any(
            expresion in texto_normalizado
            for expresion in ["gracias", "te agradezco"]
        ):
            return "agradecimiento"

        if any(
            expresion in texto_normalizado
            for expresion in [
                "que es categoria",
                "que es una categoria",
                "define categoria",
                "significa categoria",
            ]
        ):
            self.tema_actual = "definicion_categoria"
            return "consulta_conocimiento"

        if any(
            expresion in texto_normalizado
            for expresion in [
                "que es subcategoria",
                "que es una subcategoria",
                "define subcategoria",
                "significa subcategoria",
            ]
        ):
            self.tema_actual = "definicion_subcategoria"
            return "consulta_conocimiento"

        if any(
            expresion in texto_normalizado
            for expresion in [
                "que datos necesito",
                "campos necesito",
                "informacion necesito",
                "atributos necesito",
            ]
        ):
            self.tema_actual = "campos_referencia"
            return "consulta_conocimiento"

        if any(
            expresion in texto_normalizado
            for expresion in [
                "valor nuevo",
                "no existe",
                "nueva categoria",
                "nueva subcategoria",
            ]
        ):
            self.tema_actual = "valor_nuevo"
            return "consulta_conocimiento"

        if any(
            expresion in texto_normalizado
            for expresion in ["mixto", "surtido", "combo", "pack"]
        ):
            self.tema_actual = "mixto"
            return "consulta_conocimiento"

        if any(
            expresion in texto_normalizado
            for expresion in [
                "dame ejemplo de como clasificar",
                "dame un ejemplo de como clasificar",
                "dame un ejemplo para clasificar",
                "dame un ejemplo de clasificacion",
                "ejemplo de clasificacion",
                "como clasificar un producto",
                "como se clasifica un producto",
                "como puedo clasificar un producto",
                "como clasifico un producto",
                "quiero aprender a clasificar un producto",
            ]
        ):
            return "ejemplo_clasificacion"

        if any(
            expresion in texto_normalizado
            for expresion in [
                "clasifica",
                "clasificar",
                "categoria corresponde",
                "subcategoria corresponde",
                "recomienda",
            ]
        ):
            return "orientar_clasificacion"

        if any(
            expresion in texto_normalizado
            for expresion in [
                "explica mas",
                "amplia",
                "dame un ejemplo",
                "continua",
            ]
        ):
            return "continuacion"

        return "desconocida"

    # Si el usuario comparte su nombre, lo recordamos durante la charla.
    def guardar_nombre(self, texto: str) -> bool:
        patrones_nombre = [
            r"me llamo\s+([a-zA-ZáéíóúÁÉÍÓÚñÑ]+)",
            r"mi nombre es\s+([a-zA-ZáéíóúÁÉÍÓÚñÑ]+)",
        ]

        for patron in patrones_nombre:
            coincidencia = re.search(
                patron,
                texto,
                re.IGNORECASE,
            )

            if coincidencia:
                self.nombre_usuario = (
                    coincidencia.group(1).capitalize()
                )
                return True

        return False

    # Compara la descripción con las reglas y toma la coincidencia más clara.
    def orientar_clasificacion(self, texto: str) -> str:
        tokens = set(
            self.tokenizador.tokenize(
                normalizar(texto)
            )
        )
        candidatos = []

        for claves, categoria, subcategoria in self.reglas_clasificacion:
            coincidencias = len(
                claves.intersection(tokens)
            )

            # La regla se usa solo cuando aparecen todas las palabras necesarias.
            if claves.issubset(tokens):
                candidatos.append(
                    (
                        coincidencias,
                        categoria,
                        subcategoria,
                    )
                )

        if not candidatos:
            return (
                "No encontré una combinación suficiente para orientar la "
                "clasificación. Incluye el tipo de producto y alguna "
                "característica relevante, por ejemplo: 'clasifica una "
                "bebida energética' o 'clasifica agua mineral con sabor'. "
                "Si el caso sigue siendo ambiguo, requiere revisión humana."
            )

        # Si hay varias opciones, elegimos la que coincide con más detalles.
        _, categoria, subcategoria = sorted(
            candidatos,
            reverse=True,
        )[0]

        return (
            f"La asistencia sugiere la Categoría '{categoria}' y "
            f"Subcategoría '{subcategoria}'. La recomendación debe "
            "revisarse con el estándar vigente y confirmarse con el área responsable."
        )

    # Guardamos la pregunta desconocida y dejamos que la conversación continúe.
    def guardar_retroalimentacion(self, pregunta: str) -> None:
        registros = []

        if self.ruta_retroalimentacion.exists():
            try:
                registros = json.loads(
                    self.ruta_retroalimentacion.read_text(
                        encoding="utf-8"
                    )
                )
            except (json.JSONDecodeError, OSError):
                # Si el archivo no se puede leer, empezamos una lista nueva.
                registros = []

        registros.append(
            {
                "fecha": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "pregunta": pregunta,
            }
        )

        self.ruta_retroalimentacion.write_text(
            json.dumps(
                registros,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    # Elegimos ejemplos diferentes para ayudar al usuario a continuar.
    def obtener_sugerencias_dinamicas(
        self,
        cantidad: int = 3,
    ) -> list[str]:
        cantidad = min(
            cantidad,
            len(self.sugerencias_consulta),
        )

        sugerencias = random.sample(
            self.sugerencias_consulta,
            k=cantidad,
        )

        # Si salen los mismos ejemplos, hacemos otro intento.
        if (
            sugerencias == self.ultimas_sugerencias
            and len(self.sugerencias_consulta) > cantidad
        ):
            sugerencias = random.sample(
                self.sugerencias_consulta,
                k=cantidad,
            )

        self.ultimas_sugerencias = sugerencias
        return sugerencias

    # Armamos una respuesta amable y le agregamos ejemplos al azar.
    def responder_consulta_desconocida(self) -> str:
        opciones = [
            respuesta
            for respuesta in self.respuestas_no_entendidas
            if respuesta != self.ultima_respuesta_desconocida
        ]

        introduccion = random.choice(
            opciones or self.respuestas_no_entendidas
        )
        self.ultima_respuesta_desconocida = introduccion

        sugerencias = self.obtener_sugerencias_dinamicas()
        lista_sugerencias = "\n".join(
            f"- {sugerencia}"
            for sugerencia in sugerencias
        )

        return (
            f"{introduccion} Puedes probar con alguna de estas opciones:\n"
            f"{lista_sugerencias}\n"
            "También puedes escribir 'ayuda' para ver todos los ejemplos."
        )

    # Con la intención identificada, elegimos la respuesta que corresponde.
    def responder(self, mensaje: str) -> str:
        self.mensajes_usuario += 1
        intencion = self.detectar_intencion(mensaje)

        self.intenciones_detectadas[intencion] = (
            self.intenciones_detectadas.get(
                intencion,
                0,
            )
            + 1
        )

        if intencion == "saludo":
            return random.choice(
                self.respuestas_saludo
            )

        if intencion == "nombre":
            if self.guardar_nombre(mensaje):
                return (
                    f"Mucho gusto, {self.nombre_usuario}. Recordaré tu "
                    "nombre durante esta sesión."
                )

            if self.nombre_usuario:
                return f"Te llamas {self.nombre_usuario}."

            return (
                "Aún no conozco tu nombre. Puedes escribir: "
                "'Me llamo Fernando'."
            )

        if intencion == "ayuda":
            return self.obtener_ayuda()

        if intencion == "estadisticas":
            tiempo_sesion = datetime.now() - self.inicio

            return (
                f"Mensajes recibidos: {self.mensajes_usuario}\n"
                f"Preguntas sin respuesta: "
                f"{len(self.preguntas_sin_respuesta)}\n"
                f"Tiempo de sesión: "
                f"{str(tiempo_sesion).split('.')[0]}\n"
                f"Intenciones detectadas: "
                f"{self.intenciones_detectadas}"
            )

        if intencion == "agradecimiento":
            return random.choice(
                [
                    "Con gusto.",
                    "Para eso estoy.",
                    "De nada. Puedes hacer otra consulta.",
                ]
            )

        if intencion == "consulta_conocimiento":
            return self.conocimientos[
                self.tema_actual
            ]

        if intencion == "ejemplo_clasificacion":
            return random.choice(
                self.ejemplos_clasificacion
            )

        if intencion == "orientar_clasificacion":
            return self.orientar_clasificacion(
                mensaje
            )

        if intencion == "continuacion":
            if self.tema_actual:
                return self.conocimientos[
                    self.tema_actual
                ]

            return (
                "Indica primero si deseas revisar Categoría, Subcategoría, "
                "valores nuevos o productos mixtos."
            )

        if intencion == "despedida":
            return (
                "Hasta pronto. La orientación del chatbot no sustituye "
                "la validación de Gobierno de Datos."
            )

        self.preguntas_sin_respuesta.append(
            mensaje
        )
        self.guardar_retroalimentacion(
            mensaje
        )

        return self.responder_consulta_desconocida()

    # Mostramos ejemplos sencillos que el usuario puede copiar o adaptar.
    def obtener_ayuda(self) -> str:
        return (
            "Puedes probar preguntas como estas:\n"
            "- ¿Qué es una categoría?\n"
            "- ¿Qué significa subcategoría?\n"
            "- ¿Qué datos necesito para clasificar?\n"
            "- Clasifica una bebida energética.\n"
            "- Clasifica agua mineral con sabor.\n"
            "- ¿Qué hago si la subcategoría no existe?\n"
            "- ¿Cómo clasifico un combo mixto?\n\n"
            "También puedes escribir 'estadísticas' para consultar un "
            "resumen de la sesión o 'salir' para terminar."
        )

    # Antes de empezar, contamos qué hace la asistencia y cómo usarla.
    def mostrar_introduccion(self) -> None:
        print("=" * 72)
        print(
            " ASISTENTE PT - CATEGORÍA Y SUBCATEGORÍA "
            "DE PRODUCTO TERMINADO "
        )
        print("=" * 72)
        print(
            "Este asistente ofrece una orientación preliminar basada en "
            "reglas controladas."
        )
        print(
            "No modifica información en sistemas productivos y no sustituye la "
            "validación del área responsable."
        )
        print()
        print("¿Cómo usar la herramienta?")
        print(
            "1. Escribe una pregunta sobre Categoría o Subcategoría."
        )
        print(
            "2. Para orientar un producto, comienza con la palabra "
            "'clasifica'."
        )
        print(
            "3. Incluye el tipo de producto y alguna característica útil."
        )
        print()
        print("Ejemplos:")
        print("- ¿Qué es una subcategoría?")
        print("- ¿Qué datos necesito para clasificar?")
        print("- Clasifica una bebida energética.")
        print("- Clasifica agua mineral con sabor.")
        print("- ¿Cómo clasifico un combo mixto?")
        print()
        print(
            "Comandos disponibles: ayuda | estadísticas | salir"
        )
        print("-" * 72)
        print()

    # Seguimos conversando hasta que el usuario escriba una despedida.
    def ejecutar(self) -> None:
        self.mostrar_introduccion()

        while True:
            try:
                mensaje = input("Tú: ").strip()
            except (EOFError, KeyboardInterrupt):
                print(
                    "\nAsistente PT: Sesión finalizada."
                )
                break

            if not mensaje:
                print(
                    "Asistente PT: Escribe un mensaje para comenzar.\n"
                )
                continue

            respuesta = self.responder(
                mensaje
            )
            print(
                f"\nAsistente PT: {respuesta}\n"
            )

            # Si el usuario se despide, cerramos la conversación.
            if re.search(
                r"\b(adios|hasta luego|salir|terminar|bye)\b",
                normalizar(mensaje),
            ):
                break


# Este bloque inicia la asistencia cuando abrimos el archivo desde la terminal.
if __name__ == "__main__":
    AsistenteClasificacionPT().ejecutar()
