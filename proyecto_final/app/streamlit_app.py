"""
Interfaz web (Streamlit) del Asistente PT - Proyecto final.
Consume la API REST en Flask (expuesta con Cloudflare Tunnel).

Configuración (Streamlit Community Cloud -> Settings -> Secrets):
    API_URL = "https://xxxx.trycloudflare.com"
    API_KEY = "opcional"
"""
import os
import uuid

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Asistente PT · Arca Continental", page_icon="🧭", layout="wide")


def _secreto(nombre, defecto=""):
    try:
        return st.secrets.get(nombre, os.getenv(nombre, defecto))
    except Exception:  # sin secrets.toml en local
        return os.getenv(nombre, defecto)


API_URL = _secreto("API_URL", "http://localhost:5000").rstrip("/")
API_KEY = _secreto("API_KEY", "")
TIMEOUT = (5, 60)  # conexión, lectura

ETIQUETAS = {
    "RECOMENDAR": ("✅", "Recomendación preliminar"),
    "RECOMENDAR_CON_ALERTA": ("⚠️", "Recomendación con alerta"),
    "PREGUNTAR": ("❓", "Necesito más información"),
    "ABSTENER": ("⛔", "Fuera de alcance"),
    "ESCALAR": ("📤", "Escalar a Gobierno de Datos"),
    "INFORMAR": ("💬", "Información"),
}


# ------------------------------------------------------------------ cliente API
def llamar_api(metodo, ruta, **kwargs):
    """Regresa (datos, error_legible). Nunca lanza excepción a la interfaz."""
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    try:
        r = requests.request(metodo, f"{API_URL}{ruta}", headers=headers, timeout=TIMEOUT, **kwargs)
    except requests.exceptions.Timeout:
        return None, "La API tardó demasiado en responder. Intenta de nuevo en unos segundos."
    except requests.exceptions.ConnectionError:
        return None, "No hay conexión con la API. Puede que el servidor o el túnel estén apagados."
    try:
        datos = r.json()
    except ValueError:
        return None, f"La API respondió algo inesperado (HTTP {r.status_code})."
    if not r.ok or not datos.get("ok", False):
        err = datos.get("error", {})
        return datos, f"{err.get('mensaje', 'Error desconocido')} (código {err.get('codigo', r.status_code)})"
    return datos, None


@st.cache_data(ttl=20, show_spinner=False)
def estado_api():
    return llamar_api("GET", "/health")


# ------------------------------------------------------------------ estado
if "sesion_id" not in st.session_state:
    st.session_state.sesion_id = uuid.uuid4().hex[:12]
    st.session_state.mensajes = []
    st.session_state.uploader_key = 0

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.title("🧭 Asistente PT")
    st.caption("Orientación de Categoría y Subcategoría de Producto Terminado")
    salud, err = estado_api()
    if err and not salud:
        st.error("API desconectada")
        st.caption(err)
    else:
        icono = {"ok": "🟢", "degradado": "🟡"}.get(salud.get("estado"), "🔴")
        st.markdown(f"{icono} **API {salud.get('estado', 'caída')}** · v{salud.get('version', '?')}")
        comp = salud.get("componentes", {})
        st.caption(" · ".join(f"{'✔' if v else '✖'} {k}" for k, v in comp.items()))
        if salud.get("estado") == "degradado":
            st.warning("El clasificador visual no está disponible: solo se procesará texto.")
    if st.button("🔄 Revisar conexión", width="stretch"):
        estado_api.clear()
        st.rerun()
    if st.button("🧹 Nueva conversación", width="stretch"):
        llamar_api("POST", "/api/v1/sesion/reiniciar", json={"sesion_id": st.session_state.sesion_id})
        st.session_state.sesion_id = uuid.uuid4().hex[:12]
        st.session_state.mensajes = []
        st.session_state.uploader_key += 1
        st.rerun()
    st.divider()
    st.markdown("**Prueba con:**")
    for ej in ["clasifica agua mineral con sabor", "clasifica una coca de 600",
               "¿cuál sería el área correspondiente?", "aprueba mi solicitud en EBX"]:
        if st.button(ej, key=f"ej_{ej}", width="stretch"):
            st.session_state.pendiente = ej
            st.rerun()

tab_chat, tab_monitor, tab_info = st.tabs(["💬 Asistente", "📈 Monitoreo", "ℹ️ Acerca de y uso responsable"])

# ------------------------------------------------------------------ chat
with tab_chat:
    st.info("Herramienta de **orientación**: no registra ni aprueba nada en EBX/SAP. "
            "La validación final siempre es de Gobierno de Datos.", icon="ℹ️")
    for m in st.session_state.mensajes:
        with st.chat_message(m["rol"], avatar="🧑" if m["rol"] == "user" else "🧭"):
            if m.get("imagen"):
                st.image(m["imagen"], width=160)
            st.markdown(m["texto"])
            if m.get("detalle"):
                d = m["detalle"]
                icono, etiqueta = ETIQUETAS.get(d["accion"], ("💬", d["accion"]))
                c1, c2, c3 = st.columns(3)
                c1.metric("Decisión del agente", f"{icono} {etiqueta}")
                c2.metric("Intención", d["intencion"] or "-", f"{d['confianza_intencion']:.0%}", delta_color="off")
                img = d.get("imagen") or {}
                c3.metric("Empaque", img.get("empaque", "sin imagen"),
                          f"{img['confianza']:.0%}" if img else None, delta_color="off")
                with st.expander("🔍 ¿Cómo decidió el agente? (traza de coordinación)"):
                    st.dataframe(pd.DataFrame(d["traza"]), hide_index=True, width="stretch")
                    st.caption(f"Latencia total: {d['latencia_ms']} ms · request_id {d.get('request_id')}")

    foto = st.file_uploader("📷 Foto del producto (opcional)", type=["jpg", "jpeg", "png", "webp"],
                            key=f"foto_{st.session_state.uploader_key}")
    if foto and foto.size > 5 * 1024 * 1024:
        st.error("La imagen supera 5 MB. Usa una foto más ligera.")
        foto = None
    texto = st.chat_input("Describe el producto o haz tu pregunta…") or st.session_state.pop("pendiente", None)
    if texto or (foto and st.button("Analizar solo la foto")):
        st.session_state.mensajes.append({"rol": "user", "texto": texto or "_(foto sin descripción)_",
                                          "imagen": foto.getvalue() if foto else None})
        archivos = {"imagen": (foto.name, foto.getvalue(), foto.type)} if foto else None
        with st.spinner("El agente está procesando tu consulta…"):
            datos, err = llamar_api("POST", "/api/v1/agente",
                                    data={"texto": texto or "", "sesion_id": st.session_state.sesion_id},
                                    files=archivos)
        if err:
            st.session_state.mensajes.append({"rol": "assistant", "texto": f"⚠️ No pude completar la operación: {err}"})
        else:
            st.session_state.mensajes.append({"rol": "assistant", "texto": datos["respuesta"], "detalle": datos})
        st.session_state.uploader_key += 1
        st.rerun()

# ------------------------------------------------------------------ monitoreo
with tab_monitor:
    if st.button("Actualizar métricas"):
        st.rerun()
    datos, err = llamar_api("GET", "/api/v1/metricas")
    if err and not datos:
        st.error(err)
    else:
        api = datos["api"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Solicitudes", api["solicitudes_totales"])
        c2.metric("Tasa de error", f"{api['tasa_error']:.1%}")
        c3.metric("Sesiones activas", datos["sesiones_activas"])
        c4.metric("Uptime", f"{api['uptime_seg'] // 60} min")
        st.subheader("Latencia por endpoint")
        st.dataframe(pd.DataFrame(api["por_endpoint"]).T, width="stretch")
        if api["acciones_agente"]:
            st.subheader("Decisiones del agente")
            st.bar_chart(pd.Series(api["acciones_agente"]))
        if api["errores_por_tipo"]:
            st.subheader("Errores registrados")
            st.json(api["errores_por_tipo"])
        if datos.get("modelos"):
            st.subheader("Métricas de los modelos (evaluación offline)")
            st.json(datos["modelos"], expanded=False)

# ------------------------------------------------------------------ info / ética
with tab_info:
    st.markdown("""
**¿Qué hace?** Orienta la Categoría y Subcategoría de un Producto Terminado a partir de una descripción
y, opcionalmente, una foto del empaque. Coordina tres componentes: un **chatbot NLP** (SVM + TF-IDF),
un **clasificador visual** (EfficientNetB0) y un **agente híbrido** que decide si recomendar, preguntar,
abstenerse o escalar.

**Uso responsable**
- Las respuestas son **preliminares**; la decisión final la toma Gobierno de Datos.
- El empaque **no define** la Categoría: solo se usa como validación cruzada.
- No subas fotos con personas ni información confidencial. Las imágenes se procesan y se **borran** al instante.
- Correos y números largos se enmascaran; el registro no guarda el texto completo.
- Si la confianza es baja o hay conflicto entre reglas, el asistente **se abstiene** en lugar de adivinar.
""")
    st.caption(f"Sesión: {st.session_state.sesion_id} · API: {API_URL}")
