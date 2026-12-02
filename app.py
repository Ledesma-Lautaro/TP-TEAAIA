import json
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from preconsulta.agente.grafo import construir_grafo, desde_formulario
from preconsulta.agente.herramientas import CAMPOS_ENTREVISTA, ficha_paciente
from preconsulta.agente.llm import CuotaAgotadaError, descripcion_llm, modelos_candidatos, usa_plantilla
from preconsulta.agente.validacion import BINARIAS, ETIQUETAS, validar_dato
from preconsulta.config import RUTA_CASOS, RUTA_METRICAS, RUTA_PACIENTES, VARIABLES

st.set_page_config(page_title="Preconsulta Neumonía", page_icon="🫁", layout="wide")

SALUDO = "Hola. Te hago unas preguntas para que el equipo médico tenga tu información antes de verte. ¿Por qué consultás hoy?"

COLORES = {"Paciente": "#9A6400", "Clasificador": "#6B45A8", "Historial": "#1B7A6A", "Falta": "#B3261E"}


def casos_demo():
    demo = {}
    for caso in json.loads(RUTA_CASOS.read_text(encoding="utf-8")):
        if caso["tipo"] == "flujo" and caso["id_paciente"] not in demo:
            datos = dict(caso["datos"])
            for campo in BINARIAS:
                datos[campo] = datos[campo] == "sí"
            demo[caso["id_paciente"]] = datos
    demo["P-0388"] |= {"temp": "3.76", "fc": ""}
    return demo


CASOS_DEMO = casos_demo()


@st.cache_resource
def grafo():
    return construir_grafo()


def etiqueta(fuente):
    return f"<span style='background:{COLORES[fuente]};color:white;padding:2px 8px;border-radius:99px;font-size:12px'>{fuente}</span>"


def reiniciar(id_paciente):
    st.session_state.hilo = f"{id_paciente}-{uuid.uuid4().hex[:8]}"
    st.session_state.resultado = None
    st.session_state.error = None


def config():
    return {"configurable": {"thread_id": st.session_state.hilo}}


def ejecutar(entrada):
    st.session_state.error = None
    st.session_state.detalle_error = None
    try:
        with st.spinner("El agente está trabajando…"):
            st.session_state.resultado = grafo().invoke(entrada, config())
    except CuotaAgotadaError as error:
        st.session_state.error = ("Se agotó por ahora la cuota gratuita de Gemini. Esperá un minuto y volvé a enviar "
                                  "tu respuesta. El modo Formulario sigue funcionando: sin cuota, el resumen se arma con la plantilla.")
        st.session_state.detalle_error = str(error)
    except Exception as error:
        st.session_state.error = (
            "El agente no pudo responder. Revisá la terminal donde corre Streamlit para ver el detalle, y que el "
            "archivo .env (en la carpeta del proyecto, junto a app.py) tenga GOOGLE_API_KEY=tu-clave."
        )
        st.session_state.detalle_error = str(error)


def mostrar_error():
    if st.session_state.get("error"):
        st.error(st.session_state.error)
        if st.session_state.get("detalle_error"):
            with st.expander("Detalle técnico"):
                st.code(st.session_state.detalle_error, language=None)


pacientes = json.loads(RUTA_PACIENTES.read_text(encoding="utf-8"))
with st.sidebar:
    st.title("🫁 Preconsulta")
    st.caption("Prueba de concepto académica con datos simulados. No da diagnósticos.")
    id_paciente = st.selectbox("Paciente", [p["id_paciente"] for p in pacientes],
                               format_func=lambda i: f"{i} · {ficha_paciente(i)['nombre']}")
    modo = st.radio("Cómo responde el paciente", ["Formulario", "Chat con el agente"])
    if st.session_state.get("paciente_actual") != (id_paciente, modo):
        st.session_state.paciente_actual = (id_paciente, modo)
        reiniciar(id_paciente)
    if st.button("Empezar de nuevo"):
        reiniciar(id_paciente)
    proveedor, modelo = descripcion_llm()
    st.caption(f"LLM: {proveedor} · {modelo}" + (" (con modelos de respaldo si está saturado)" if len(modelos_candidatos()) > 1 else ""))

ficha = ficha_paciente(id_paciente)
tab_paciente, tab_medico, tab_traza = st.tabs(["👤 Paciente", "🩺 Médico", "🔍 Cómo se generó"])

with tab_paciente:
    st.subheader(f"{ficha['nombre']} · {ficha['edad']} años")
    if modo == "Formulario":
        base = CASOS_DEMO.get(id_paciente, {})
        with st.form("formulario"):
            datos = {"motivo": st.text_input("¿Por qué consultás?", base.get("motivo", ""))}
            columnas = st.columns(4)
            for i, campo in enumerate(["temp", "spo2", "fr", "fc"]):
                nombre, unidad = VARIABLES[campo][0], VARIABLES[campo][1]
                datos[campo] = columnas[i].text_input(f"{nombre} ({unidad})", base.get(campo, ""), help="Dejalo vacío si no lo sabés")
            columnas = st.columns(4)
            for i, campo in enumerate(BINARIAS):
                datos[campo] = "sí" if columnas[i].checkbox(ETIQUETAS[campo], base.get(campo, False)) else "no"
            datos["medicacion"] = st.text_input("Medicación habitual", base.get("medicacion", ""))
            datos["alergias"] = st.text_input("Alergias a medicamentos", base.get("alergias", ""), help="Escribí «no sé» si no lo sabés")
            enviar = st.form_submit_button("Enviar al médico", type="primary")

        revision = {c: validar_dato(c, datos.get(c)) for c in CAMPOS_ENTREVISTA}
        problemas = {c: r for c, r in revision.items() if r["estado"] in {"fuera_de_rango", "invalido"}}
        for r in problemas.values():
            st.warning(f"**{r['etiqueta']}**: {r['mensaje']}")
        if all(revision[c]["estado"] == "faltante" for c in ["motivo", "temp", "spo2", "fr", "fc"]):
            st.info("Faltan el motivo y todos los signos vitales: la estimación del clasificador va a ser poco informativa.")
        if enviar:
            if problemas:
                st.error("Corregí los valores marcados antes de enviar.")
            else:
                ejecutar(desde_formulario(id_paciente, datos))
                mostrar_error()
                if st.session_state.resultado and not st.session_state.error:
                    st.success("Listo. El resumen está en la pestaña Médico.")
    else:
        estado = grafo().get_state(config()).values
        for m in estado.get("messages", []):
            if isinstance(m, HumanMessage):
                st.chat_message("user").write(m.content)
            elif isinstance(m, AIMessage) and m.text:
                st.chat_message("assistant").write(m.text)
        if not estado.get("messages"):
            st.chat_message("assistant").write(SALUDO)
        mostrar_error()
        sin_llm = usa_plantilla()
        if sin_llm:
            st.warning("El chat necesita un LLM y no hay ninguno configurado. Creá el archivo .env a partir de "
                       ".env.example con tu GOOGLE_API_KEY y reiniciá Streamlit, o usá el modo Formulario.")
        if estado.get("resumen"):
            st.success("Entrevista terminada. El resumen está en la pestaña Médico.")
        elif texto := st.chat_input("Escribí tu respuesta", disabled=sin_llm):
            entrada = {"messages": [HumanMessage(texto)]}
            if not estado:
                entrada = {"id_paciente": id_paciente, "messages": [AIMessage(SALUDO), HumanMessage(texto)]}
            ejecutar(entrada)
            st.rerun()

resultado = st.session_state.get("resultado") or grafo().get_state(config()).values

with tab_medico:
    resumen = resultado.get("resumen") if resultado else None
    if not resumen:
        st.info("Todavía no hay resumen. Completá la preconsulta en la pestaña Paciente.")
    else:
        p = resultado["prediccion"]
        st.subheader(f"Resumen de preconsulta · {ficha['nombre']} ({id_paciente})")
        if resultado.get("alarmas"):
            st.error("**⚠️ Señales de alarma: priorizar la atención**\n\n" + "\n".join(f"- **{a['origen']}:** {a['texto']}" for a in resultado["alarmas"]))
        st.markdown(f"**Motivo:** {resumen['motivo']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Probabilidad de neumonía", f"{p['probabilidad']:.2f}", help="Estimación del clasificador, no es un diagnóstico")
        c2.metric("Umbral de cribado", f"{p['umbral']:.2f}", help="Se eligió bajo a propósito para no perder neumonías (recall ≥ 0,85 en validación), así que muchos casos con riesgo bajo quedan por encima")
        c3.metric("Cribado", "Sobre el umbral" if p["clase"] == "neumonía" else "Bajo el umbral",
                  help="Sobre el umbral significa que conviene que el médico descarte neumonía, no que el paciente la tenga")

        st.markdown(f"#### {etiqueta('Paciente')} Lo que declaró", unsafe_allow_html=True)
        for item in resumen["declarado_por_paciente"]:
            st.markdown(f"- {item}")
        st.markdown(f"#### {etiqueta('Clasificador')} Resultado del modelo", unsafe_allow_html=True)
        st.markdown(resumen["resultado_clasificador"])
        if resultado.get("explicacion"):
            with st.expander("¿Qué variables pesaron más en esta predicción?"):
                e = resultado["explicacion"]
                st.caption(f"Partiendo del riesgo promedio ({e['probabilidad_base']:.2f}), cada variable sube o baja la estimación. Valores en log-odds (contribuciones SHAP de XGBoost). Un dato faltante aporta poco porque el modelo se entrenó con datos faltantes.")
                st.bar_chart({a["etiqueta"]: a["aporte_logodds"] for a in e["todos"] if a["aporte_logodds"] != 0}, horizontal=True)
                for a in e["principales"]:
                    st.markdown(f"- **{a['etiqueta']}** = {a['valor'] if a['valor'] is not None else 'faltante'}: {a['efecto']} ({a['aporte_logodds']:+.2f})")
        st.markdown(f"#### {etiqueta('Historial')} Antecedentes", unsafe_allow_html=True)
        if resumen["sin_antecedentes_relevantes"] or not resumen["antecedentes"]:
            st.markdown("_No se encontraron antecedentes relevantes en el historial._")
        textos = {n["id_nota"]: n for n in resultado["antecedentes"]["notas"]}
        for a in resumen["antecedentes"]:
            with st.expander(f"{a['fecha']} · {a['resumen']}  [{a['id_nota']}]"):
                nota = textos.get(a["id_nota"])
                st.write(nota["texto"] if nota else "⚠️ Esta nota no está entre las recuperadas.")
        st.markdown(f"#### {etiqueta('Falta')} Información faltante o a confirmar", unsafe_allow_html=True)
        for item in resumen["informacion_faltante"] or ["Nada"]:
            st.markdown(f"- {item}")
        if resultado.get("problemas_verificacion"):
            st.error("El verificador encontró problemas que no se pudieron corregir:\n\n" + "\n".join(f"- {x}" for x in resultado["problemas_verificacion"]))
        else:
            st.caption(f"✅ Verificado automáticamente en {resultado['intentos_resumen']} intento(s).")

with tab_traza:
    if not resultado or not resultado.get("traza"):
        st.info("Acá vas a ver cada decisión del agente.")
    else:
        st.markdown("#### Decisiones del agente")
        for paso in resultado["traza"]:
            st.markdown(f"- {paso}")
        st.markdown("#### Validación de datos")
        st.dataframe([{"Dato": v["etiqueta"], "Estado": v["estado"], "Valor": "" if v["valor"] is None else ("sí" if v["valor"] else "no") if v["campo"] in BINARIAS else f"{v['valor']:g}" if isinstance(v["valor"], float) else str(v["valor"]), "Nota": v["mensaje"]} for v in resultado["validacion"].values()],
                     hide_index=True, width="stretch")
        if resultado.get("antecedentes"):
            a = resultado["antecedentes"]
            st.markdown(f"#### Recuperación (umbral {a['umbral']}, {a['notas_indexadas_del_paciente']} notas del paciente)")
            filas = [{"Nota": n["id_nota"], "Fecha": n["fecha"], "Similitud": n["similitud"], "Usada": "sí"} for n in a["notas"]]
            filas += [{"Nota": i, "Fecha": "", "Similitud": s, "Usada": "no (bajo el umbral)"} for i, s in a["descartadas_por_umbral"]]
            st.dataframe(filas, hide_index=True, width="stretch")
        metricas = json.loads(RUTA_METRICAS.read_text(encoding="utf-8"))
        st.markdown("#### Modelo de ML")
        st.markdown(f"{metricas['modelo']} · {metricas['dataset']} · objetivo: {metricas['objetivo']} · "
                    f"AUROC en test {metricas['test']['auroc']} · recall {metricas['test']['recall_sensibilidad']}")
