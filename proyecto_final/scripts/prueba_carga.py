"""
Prueba de desempeño y escalabilidad: usuarios concurrentes contra la API.
Uso:  python scripts/prueba_carga.py --url https://xxxx.trycloudflare.com --img imagenes_prueba/lata.jpg
Genera evidencias/prueba_carga.csv
"""
import argparse, csv, os, statistics, time, uuid
from concurrent.futures import ThreadPoolExecutor
import requests

FRASES = ["clasifica agua mineral con sabor", "clasifica una coca de 600", "hola", "¿qué es una subcategoría?"]


def una(url, h, i, img):
    files = {"imagen": ("f.jpg", open(img, "rb"))} if (img and i % 4 == 0) else None
    t = time.perf_counter()
    try:
        r = requests.post(f"{url}/api/v1/agente", data={"texto": FRASES[i % 4], "sesion_id": uuid.uuid4().hex[:8]},
                          files=files, headers=h, timeout=90)
        ok = r.ok
    except requests.RequestException:
        ok = False
    return ok, (time.perf_counter() - t) * 1000, files is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--img")
    ap.add_argument("--niveles", default="1,5,10,20"); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    a = ap.parse_args()
    url, h = a.url.rstrip("/"), ({"X-API-Key": a.api_key} if a.api_key else {})
    os.makedirs("evidencias", exist_ok=True)
    filas = []
    for c in map(int, a.niveles.split(",")):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(c) as ex:
            res = list(ex.map(lambda i: una(url, h, i, a.img), range(a.n)))
        dur = time.perf_counter() - t0
        lat = sorted(r[1] for r in res if r[0]); err = sum(not r[0] for r in res)
        p = lambda q: round(lat[min(len(lat) - 1, int(q * (len(lat) - 1)))]) if lat else None
        fila = {"concurrencia": c, "solicitudes": a.n, "errores": err, "throughput_rps": round(a.n / dur, 2),
                "lat_media_ms": round(statistics.mean(lat)) if lat else None, "lat_p50_ms": p(.5), "lat_p95_ms": p(.95)}
        filas.append(fila); print(fila)
    with open("evidencias/prueba_carga.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=filas[0].keys()); w.writeheader(); w.writerows(filas)


if __name__ == "__main__":
    main()
