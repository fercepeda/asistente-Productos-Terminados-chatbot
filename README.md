# Asistente PT · Clasificación preliminar de Productos Terminados

Asistente que orienta la **Categoría y Subcategoría de Producto Terminado** (Arca Continental) con base en el
estándar AC-GL-DS2010. Es una herramienta de orientación: **no registra ni aprueba nada en EBX/SAP**; la
validación final la hace Gobierno de Datos.

**App pública:** https://asistente-appuctos-terminados-chatbot-b4bbb4flaerdjzcjslkhrv.streamlit.app

## Evolución del proyecto
| Etapa | Carpeta / archivo | Contenido |
|---|---|---|
| Avance 1 | `chatbot_clasificacion_pt.py` | Chatbot basado en reglas |
| Avance 2 | `Fase2_GitHub_Colab/fase2/` | PLN + clasificador de intenciones (SVM) + clasificador visual (EfficientNetB0) |
| **Proyecto final** | `proyecto_final/` | Agente híbrido + API REST Flask + interfaz Streamlit + pruebas + despliegue |

## Proyecto final
```
proyecto_final/
├── agente/agente_pt.py        agente HÍBRIDO (capa reactiva + deliberativa, memoria por sesión, traza)
├── api/app.py                 API REST Flask  · api/servicios.py (carga de modelos) · api/monitoreo.py
├── app/streamlit_app.py       interfaz web (chat + foto, traza, monitoreo, uso responsable)
├── fase2/                     código de la Fase 2; los modelos se copian desde Drive a fase2/modelos/
├── scripts/                   pruebas funcionales (19 casos) y prueba de carga (1/5/10/20 usuarios)
├── tests/                     pruebas unitarias del agente (pytest)
└── docs/despliegue_colab.md   guía de despliegue (Colab + Cloudflare Tunnel + Streamlit Cloud)
```

Autor: Fernando Cepeda Lara · Matrícula 7312521 · Universidad Tecmilenio · MBIA2602
