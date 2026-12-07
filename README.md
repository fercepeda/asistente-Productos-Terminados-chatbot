# Asistente PT · Clasificación preliminar de Productos Terminados

Asistente que orienta la **Categoría y Subcategoría de Producto Terminado** (Arca Continental) con base en el estándar AC-GL-DS2010. Es una herramienta de orientación: **no registra ni aprueba nada en EBX/SAP**; la validación final la hace Gobierno de Datos.

**App pública:** https://asistente-appuctos-terminados-chatbot-b4bbb4flaerdjzcjslkhrv.streamlit.app

> Si la app muestra «This app is sleeping», da clic en el botón para despertarla (tarda cerca de un minuto). Si muestra «API desconectada», el túnel público de la API cambió de URL; ver *Despliegue*.

## Evolución del proyecto

| Etapa | Carpeta / archivo | Contenido |
|---|---|---|
| Avance 1 | `chatbot_clasificacion_pt.py` | Chatbot basado en reglas |
| Avance 2 | `Fase2_GitHub_Colab/fase2/` | PLN + clasificador de intenciones (SVM) + clasificador visual (EfficientNetB0) |
| **Proyecto final** | `proyecto_final/` | Agente híbrido + API REST Flask + interfaz Streamlit + OCR + pruebas + despliegue |

## Arquitectura

Usuario → **Streamlit Community Cloud** (interfaz) → **Cloudflare Tunnel** (URL pública HTTPS) → **API REST Flask** en una VM de Google Cloud → **agente híbrido** → chatbot NLP (SVM + reglas del estándar), clasificador visual (EfficientNetB0 en TFLite) y lector de etiquetas (OCR).

El agente decide entre seis acciones: recomendar, recomendar con alerta, preguntar, escalar, abstenerse e informar, y registra cada paso en una traza que la interfaz muestra.

## Estructura de `proyecto_final/`

| Carpeta / archivo | Contenido |
|---|---|
| `agente/` | `agente_pt.py` (agente híbrido v4.0.0) y `ocr_pt.py` (lector de etiquetas) |
| `api/` | `app.py` (endpoints Flask), `servicios.py` (carga de modelos), `monitoreo.py`, `vision_lite.py` (visión TFLite) |
| `app/` | `streamlit_app.py` (chat, foto, traza, monitoreo y uso responsable) |
| `fase2/` | Código de la Fase 2. Los modelos no se suben: se copian desde Drive a `fase2/modelos/` |
| `scripts/` | `pruebas_funcionales.py` (28 casos: 25 principales y 3 de OCR), `prueba_carga.py` (1/5/10/20 usuarios), `convertir_tflite.py` |
| `tests/` | `test_agente.py`: 24 pruebas unitarias del agente (pytest) |
| `docs/` | `despliegue_colab.md` (primer despliegue en Colab), `instalar_api_gratis.sh` y `ver_url.sh` (API permanente en la VM) |
| `requirements-api.txt`, `requirements-vm.txt` | Dependencias de la API (Colab) y de la VM ligera |

## Despliegue

- **Interfaz:** Streamlit Community Cloud, desde `proyecto_final/app/streamlit_app.py`. La URL de la API se guarda en el *Secret* `API_URL`.
- **API:** corre como servicio permanente (systemd: `asistente-api` y `asistente-tunel`) en una VM de Google Cloud. `docs/instalar_api_gratis.sh` instala todo y `docs/ver_url.sh` muestra la URL pública vigente del túnel.
- **Primer despliegue:** en Google Colab, descrito en `docs/despliegue_colab.md`.
- **Modelos:** `modelo_empaques.tflite` y `modelo_intenciones.joblib`, exportados desde el notebook de la Fase 2 a Google Drive y copiados a `fase2/modelos/`.

Si la URL del túnel cambia (por ejemplo, al reiniciar la VM), se consulta con `bash ver_url.sh` y se actualiza `API_URL` en los *Secrets* de Streamlit.

## Resultados principales

| Componente | Resultado |
|---|---|
| Chatbot (intenciones) | 77.2 % de accuracy en prueba y 80.0 % en 45 frases de robustez |
| Clasificador visual (Open Images) | 97.0 % de accuracy; en **fotos propias**, 20/30 (66.7 %), con bolsa 2/8 |
| Pruebas funcionales de la aplicación | 25/25 casos principales; OCR exploratorio 0/3 |
| Pruebas unitarias del agente | 24/24 |
| Prueba de carga | 0 errores con 1, 5, 10 y 20 usuarios simultáneos |

Las limitaciones y el plan de mejoras están documentados en el informe técnico.

Autor: Fernando Cepeda Lara · Matrícula 7312521 · Universidad Tecmilenio · MBIA2602
