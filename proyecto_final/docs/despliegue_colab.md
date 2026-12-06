# Despliegue: API Flask (Colab) + Cloudflare Tunnel + Streamlit Community Cloud

```
Usuario ──► Streamlit Community Cloud (app/streamlit_app.py)
                 │ HTTPS (requests, timeout, manejo de errores)
                 ▼
          Cloudflare Tunnel (https://xxxx.trycloudflare.com)
                 ▼
          API REST Flask :5000 (Colab) ──► Agente híbrido ──► Chatbot NLP (SVM)
                                                        └──► Clasificador visual (EfficientNetB0)
```

## Paso 0 · Exportar modelos (una sola vez, en el notebook de la Fase 2 después de entrenar)
```python
from google.colab import drive; drive.mount("/content/drive")
import os, json, shutil
D = "/content/drive/MyDrive/asistente_pt/modelos"
os.makedirs(D, exist_ok=True)
modelo.save(f"{D}/modelo_empaques.keras")
shutil.copy("resultados_texto/modelo_intenciones.joblib", D)
json.dump(resultados_vision, open(f"{D}/resultados_visuales.json", "w"))
```

## Paso 1 · Levantar la API en Colab
```python
from google.colab import drive; drive.mount("/content/drive")
!rm -rf /content/repo
!git clone -q https://github.com/fercepeda/asistente-Productos-Terminados-chatbot.git /content/repo
%cd /content/repo/proyecto_final
!mkdir -p fase2/modelos imagenes_prueba
!cp /content/drive/MyDrive/asistente_pt/modelos/* fase2/modelos/
!cp /content/*.jpg imagenes_prueba/
!pip install -q -r requirements-api.txt
import subprocess, time, os
os.environ["API_KEY"] = ""          # opcional: si pones llave, úsala también en los Secrets de Streamlit
api = subprocess.Popen(["python", "-m", "api.app"], stdout=open("api.log", "w"), stderr=subprocess.STDOUT)
time.sleep(30)
!curl -s localhost:5000/health
```

## Paso 2 · Exponerla con Cloudflare Tunnel
```python
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
import re
tunel = subprocess.Popen(["./cloudflared", "tunnel", "--url", "http://localhost:5000", "--no-autoupdate"],
                         stderr=open("tunel.log", "w"))
time.sleep(12)
URL = re.search(r"https://[\w-]+\.trycloudflare\.com", open("tunel.log").read()).group()
print("API pública:", URL)
!curl -s {URL}/health
```
⚠️ La URL de trycloudflare cambia cada vez que se reinicia el túnel: actualiza el Secret `API_URL` en Streamlit.
Mantén la pestaña de Colab abierta durante la revisión y la grabación del video.

## Paso 3 · Streamlit Community Cloud
- share.streamlit.io → **Create app** → repositorio `asistente-Productos-Terminados-chatbot`, rama `main`.
- Main file path: `proyecto_final/app/streamlit_app.py`.
- Advanced settings → **Secrets**: `API_URL = "https://....trycloudflare.com"`.
- Deploy → copia la URL pública `https://....streamlit.app`.

## Paso 4 · Evidencias (desde Colab, con la API arriba)
```python
!python scripts/pruebas_funcionales.py --url {URL} --imgs imagenes_prueba
!python scripts/prueba_carga.py --url {URL} --img imagenes_prueba/lata.jpg
!tail -5 logs/api.jsonl
!zip -r evidencias.zip evidencias logs
```
Capturas sugeridas: /health en el navegador, salida del túnel, panel de Streamlit Cloud (deploy OK),
app funcionando, traza del agente, pestaña Monitoreo, salida de las pruebas.

## Local (opcional)
```
python -m api.app                      # terminal 1
streamlit run app/streamlit_app.py     # terminal 2
python -m pytest -q tests/             # pruebas unitarias del agente
```
