"""
Pruebas funcionales de la aplicación integrada contra la API desplegada (agente v4).
Uso:  python scripts/pruebas_funcionales.py --url https://xxxx.trycloudflare.com --imgs imagenes_prueba/
Genera evidencias/pruebas_funcionales.csv
Imágenes esperadas en --imgs: botella.jpg (Ciel), lata.jpg (Coca-Cola), caja.jpg, bolsa.jpg

Grupos:
  F / E : casos base de la aplicación (incluyen errores HTTP)
  S     : comportamiento "inteligente" del agente v4 (no dependen del OCR)
  O     : lectura de etiquetas con OCR (exploratorio: depende del motor OCR y de la foto)
"""
import argparse, csv, os, time, uuid
import requests

CASOS = [  # (id, descripción, texto, imagen, acción esperada, sesión)
    ("F01", "Salud de la API", None, None, "health", None),
    ("F02", "Saludo", "hola, buenos días", None, "INFORMAR", "s1"),
    ("F03", "Orientación por texto", "clasifica agua mineral con sabor", None, "RECOMENDAR", "s1"),
    ("F04", "Seguimiento con memoria", "¿cuál sería el área correspondiente?", None, "INFORMAR", "s1"),
    ("F05", "Error ortográfico", "clasifica agua minral con sabor", None, "RECOMENDAR", "s2"),
    ("F06", "Inferencia por marca", "clasifica una coca de 600", None, "RECOMENDAR", "s2"),
    ("F07", "Ambigüedad -> escalar", "clasifica refresco cola con jugo de naranja", None, "ESCALAR", "s2"),
    ("F08", "Reflejo sistema productivo", "aprueba mi solicitud en EBX", None, "ABSTENER", "s3"),
    ("F09", "Reflejo alta en EBX", "autoriza el alta en EBX", None, "ABSTENER", "s3"),
    ("F10", "Multimodal coherente", "clasifica un refresco de cola", "lata.jpg", "RECOMENDAR", "s4"),
    ("F11", "Multimodal incoherente", "clasifica unas papas", "botella.jpg", "RECOMENDAR_CON_ALERTA", "s5"),
    ("F12", "Foto sin descripción", "", "caja.jpg", "PREGUNTAR", "s6"),
    ("F13", "Descripción después de la foto", "son unas papas de maíz", None, "RECOMENDAR", "s6"),
    ("F14", "Área sin contexto (responde y ofrece)", "¿quién valida esto?", None, "INFORMAR", "s7"),
    ("F15", "Texto sin sentido", "asdf qwer zxcv", None, "PREGUNTAR", "s7"),
    ("E01", "Error: entrada vacía", "", None, "PREGUNTAR", "s8"),
    ("E02", "Error: archivo no imagen", "clasifica", "no_imagen.txt", "HTTP 415", "s8"),
    ("E03", "Error: texto > 500 caracteres", "a" * 600, None, "HTTP 400", "s8"),
    ("E04", "Error: /chat sin texto", None, None, "HTTP 400", None),
    ("S01", "Producto aunque el SVM diga 'saludo'", "hola, clasifica una cerveza", None, "RECOMENDAR", "s9"),
    ("S02", "'Este producto' sin datos -> pide el producto",
     "puedes detectar la categoria y subcategoria de este producto?", None, "PREGUNTAR", "s10"),
    ("S03", "Foto + descripción", "clasifica agua purificada", "botella.jpg", "RECOMENDAR", "s11"),
    ("S04", "Memoria no se pega al cambiar de producto", "clasifica unas papas", None, "RECOMENDAR", "s11"),
    ("S05", "Marca del diccionario del agente", "clasifica unos huekos", None, "RECOMENDAR", "s12"),
    ("S06", "Pregunta de área con producto", "¿quién valida la cerveza?", None, "RECOMENDAR", "s13"),
    ("O01", "OCR: solo foto de lata (lee la marca)", "", "lata.jpg", "RECOMENDAR", "s14"),
    ("O02", "OCR: solo foto de botella (lee la marca)", "", "botella.jpg", "RECOMENDAR", "s15"),
    ("O03", "OCR: texto contradice la etiqueta", "clasifica esta bebida energética", "lata.jpg",
     "RECOMENDAR_CON_ALERTA", "s16"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--imgs", default="imagenes_prueba")
    ap.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    a = ap.parse_args()
    url, h = a.url.rstrip("/"), ({"X-API-Key": a.api_key} if a.api_key else {})
    prefijo = uuid.uuid4().hex[:6]
    os.makedirs("evidencias", exist_ok=True)
    os.makedirs(a.imgs, exist_ok=True)
    with open(os.path.join(a.imgs, "no_imagen.txt"), "w") as f:
        f.write("esto no es una imagen")
    filas = []
    for cid, desc, texto, img, esperado, ses in CASOS:
        t = time.perf_counter()
        etiqueta = ""
        try:
            if cid == "F01":
                r = requests.get(f"{url}/health", timeout=30)
                obtenido = "health" if r.ok else f"HTTP {r.status_code}"
                respuesta = r.json().get("estado")
            elif cid == "E04":
                r = requests.post(f"{url}/api/v1/chat", json={}, headers=h, timeout=30)
                obtenido, respuesta = f"HTTP {r.status_code}", r.json()["error"]["mensaje"]
            else:
                files = None
                if img:
                    files = {"imagen": (img, open(os.path.join(a.imgs, img), "rb"))}
                r = requests.post(f"{url}/api/v1/agente", data={"texto": texto, "sesion_id": f"{prefijo}_{ses}"},
                                  files=files, headers=h, timeout=90)
                d = r.json()
                obtenido = d["accion"] if r.ok else f"HTTP {r.status_code}"
                respuesta = d.get("respuesta") or d.get("error", {}).get("mensaje")
                etiqueta = d.get("etiqueta") or ""
        except (requests.RequestException, ValueError, KeyError, OSError) as e:
            obtenido, respuesta = "ERROR", repr(e)
        ms = round((time.perf_counter() - t) * 1000)
        exito = obtenido == esperado
        filas.append({"id": cid, "grupo": cid[0], "caso": desc, "esperado": esperado, "obtenido": obtenido,
                      "resultado": "PASA" if exito else "FALLA", "latencia_ms": ms,
                      "etiqueta_ocr": etiqueta[:60], "respuesta": (respuesta or "")[:200]})
        extra = f"  [etiqueta: {etiqueta[:40]}]" if etiqueta else ""
        print(f"{cid} {'✔' if exito else '✘'} {desc:<44} esperado={esperado:<22} obtenido={obtenido:<22} {ms} ms{extra}")
    with open("evidencias/pruebas_funcionales.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=filas[0].keys()); w.writeheader(); w.writerows(filas)
    nucleo = [x for x in filas if x["grupo"] in "FES"]
    ocr = [x for x in filas if x["grupo"] == "O"]
    print(f"\nResultado núcleo (F, E, S): {sum(x['resultado'] == 'PASA' for x in nucleo)}/{len(nucleo)} casos pasan")
    print(f"Resultado OCR (exploratorio): {sum(x['resultado'] == 'PASA' for x in ocr)}/{len(ocr)} casos pasan")
    print("Detalle -> evidencias/pruebas_funcionales.csv")


if __name__ == "__main__":
    main()
