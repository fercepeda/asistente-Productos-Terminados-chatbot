"""Monitoreo básico de la API: conteos, latencias (p50/p95), errores y log JSONL sin datos sensibles."""
import json
import os
import statistics
import threading
import time
from collections import defaultdict, deque

RUTA_LOG = os.getenv("RUTA_LOG", "logs/api.jsonl")


class Monitor:
    def __init__(self, ventana: int = 1000):
        self.inicio = time.time()
        self._lock = threading.Lock()
        self._lat = defaultdict(lambda: deque(maxlen=ventana))
        self._conteo = defaultdict(int)
        self._errores = defaultdict(int)
        self._acciones = defaultdict(int)
        os.makedirs(os.path.dirname(RUTA_LOG) or ".", exist_ok=True)

    def registrar(self, endpoint: str, status: int, ms: float, request_id: str, extra: dict | None = None):
        with self._lock:
            self._conteo[endpoint] += 1
            self._lat[endpoint].append(ms)
            if status >= 400:
                self._errores[f"{endpoint}:{status}"] += 1
            if extra and extra.get("accion"):
                self._acciones[extra["accion"]] += 1
        evento = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "request_id": request_id,
                  "endpoint": endpoint, "status": status, "ms": round(ms, 1), **(extra or {})}
        try:
            with open(RUTA_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(evento, ensure_ascii=False) + "\n")
        except OSError:
            pass  # el log nunca debe tumbar la API

    @staticmethod
    def _percentil(valores, p):
        if not valores:
            return None
        v = sorted(valores)
        return round(v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))], 1)

    def resumen(self) -> dict:
        with self._lock:
            endpoints = {
                ep: {"solicitudes": self._conteo[ep],
                     "lat_media_ms": round(statistics.mean(l), 1) if l else None,
                     "lat_p50_ms": self._percentil(l, 50),
                     "lat_p95_ms": self._percentil(l, 95)}
                for ep, l in self._lat.items()
            }
            total = sum(self._conteo.values())
            errores = sum(self._errores.values())
            return {"uptime_seg": round(time.time() - self.inicio),
                    "solicitudes_totales": total,
                    "errores_totales": errores,
                    "tasa_error": round(errores / total, 4) if total else 0.0,
                    "por_endpoint": endpoints,
                    "errores_por_tipo": dict(self._errores),
                    "acciones_agente": dict(self._acciones)}
