# Despliegue: API Flask (Colab) + Cloudflare Tunnel + Streamlit Community Cloud (agente v4)

```
Usuario ──► Streamlit Community Cloud (app/streamlit_app.py)
                 │ HTTPS
                 ▼
          Cloudflare Tunnel (https://xxxx.trycloudflare.com)
                 ▼
          API REST Flask :5000 (Colab) ──► Agente híbrido v4 ──► Chatbot NLP (SVM + reglas AC-GL-DS2010)
                                                           ├──► Clasificador visual (EfficientNetB0)
                                                           ├──► Lector de etiquetas OCR (EasyOCR / Tesseract)
                                                           └──► Diccionario de marcas del agente
```

## Paso 1 · Levantar la API en Colab
```python
from google.colab import drive; drive.mount("/content/drive")
!rm -rf /content/repo
!git clone -q https://github.com/fercepeda/asistente-Productos-Terminados-chatbot.git /content/repo
%cd /content/repo/proyecto_final
!mkdir -p fase2/modelos imagenes_prueba
!cp /content/drive/MyDrive/asistente_pt/modelos/* fase2/modelos/
!apt-get -qq install -y tesseract-ocr tesseract-ocr-spa > /dev/null
!pip install -q -r requirements-api.txt
import subprocess, time, os
os.environ["API_KEY"] = ""
os.environ["LIMITE_POR_MIN"] = "1000"
os.environ["OCR_MOTOR"] = "auto"      # auto | easyocr | tesseract | ninguno
api = subprocess.Popen(["python", "-m", "api.app"], stdout=open("api.log", "w"), stderr=subprocess.STDOUT)
time.sleep(90)                        # EasyOCR descarga sus modelos la primera vez
!curl -s localhost:5000/health
```
En `/health`, `tiempos_carga` debe mostrar `ocr_easyocr` (o `ocr_tesseract` como respaldo).

## Paso 2 · Cloudflare Tunnel
```python
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
import re
tunel = subprocess.Popen(["./cloudflared", "tunnel", "--url", "http://localhost:5000", "--no-autoupdate"],
                         stderr=open("tunel.log", "w"))
time.sleep(12)
URL = re.search(r"https://[\w-]+\.trycloudflare\.com", open("tunel.log").read()).group()
print("API pública:", URL)
```
⚠️ La URL cambia si se reinicia el túnel: actualiza el Secret `API_URL` en Streamlit.

## Paso 3 · Streamlit Community Cloud
Main file path: `proyecto_final/app/streamlit_app.py` · Secrets: `API_URL = "https://....trycloudflare.com"`.

## Paso 4 · Evidencias
```python
!python scripts/pruebas_funcionales.py --url {URL} --imgs imagenes_prueba
!python scripts/prueba_carga.py --url {URL} --img imagenes_prueba/lata.jpg
!python -m pytest -q tests/
!zip -r evidencias.zip evidencias logs
```
