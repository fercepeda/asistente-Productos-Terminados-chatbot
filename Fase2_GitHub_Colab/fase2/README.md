# Asistente PT · Fase 2 (PLN + visión por computadora)

Segunda versión del asistente que orienta la clasificación de Categoría y Subcategoría
de Productos Terminados. Agrega un clasificador de intenciones (TF-IDF + SVM) y un
clasificador visual de empaques (EfficientNetB0 con transferencia de aprendizaje).

## Cómo ejecutarlo en Google Colab
1. Abre `Asistente_PT_Fase2.ipynb` en Colab y activa GPU (Entorno de ejecución → T4).
2. Ejecuta las celdas en orden. La primera clona este repositorio y entra a `fase2/`.
3. La sección 4 descarga las imágenes de Open Images V7 (unos minutos).
4. La última celda descarga `resultados_fase2.zip` con métricas y figuras.

## Ejecución local (solo texto)
```bash
pip install -r requirements.txt
python generar_dataset_intenciones.py
python entrenar_clasificador_texto.py
```

## Archivos
| Archivo | Para qué sirve |
|---|---|
| `generar_dataset_intenciones.py` | Crea `dataset_intenciones.csv` (15 intenciones) |
| `prueba_robustez.csv` | 45 frases nunca vistas: sinónimos, errores, marcas |
| `nlp_pt.py` | Normalización, tokenización, stopwords y stemming |
| `entrenar_clasificador_texto.py` | Compara BoW/TF-IDF con Naive Bayes y SVM |
| `clasificador_visual.py` | Dataset de imágenes y EfficientNetB0 |
| `asistente_pt.py` | Reglas trazables, abstención e integración multimodal |

El asistente orienta; no aprueba ni registra información en sistemas productivos.
Fuente de las reglas: Estándar de datos AC-GL-DS2010 Categoría y Subcategoría PT.
