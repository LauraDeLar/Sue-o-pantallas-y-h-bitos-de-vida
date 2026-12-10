import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Reglas de calidad del informe (sección 2.3): límites válidos de cada variable
REGLAS = {
    'study_hours_per_day':  (0.0, 16.0),
    'mental_health_rating': (1, 10),
    'netflix_hours':        (0.0, 16.0),
    'social_media_hours':   (0.0, 16.0),
    'exercise_frequency':   (0, 7),
    'sleep_hours':          (2.0, 14.0),
}
LIMITE_HORAS_DIA = 24   # regla de consistencia (a)

# Configuración de la página
st.set_page_config(
    page_title="SmartAcademy - Predictor de Calificaciones",
    page_icon="🎓",
    layout="centered"
)

# Estilo CSS personalizado para un aspecto más dinámico y lindo
st.markdown("""
    <style>
    .main {
        background-color: #f7f9fa;
    }
    .stApp h1 {
        color: #0B6B6A;
        font-family: 'Segoe UI', sans-serif;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1.1rem;
        font-weight: 600;
        color: #4A5568;
    }
    .stTabs [aria-selected="true"] {
        color: #0B6B6A !important;
        border-color: #0B6B6A !important;
    }
    .metric-container {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #0B6B6A;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-top: 15px;
    }
    .sidebar-info {
        font-size: 0.9rem;
        color: #4A5568;
    }
    </style>
""", unsafe_allow_html=True)

# Título de la Aplicación con Header estilizado
st.markdown("<h1>🎓 SmartAcademy AI</h1>", unsafe_allow_html=True)
st.markdown("### **Optimizador de Hábitos y Predicción de Rendimiento Académico**")
st.write("Esta herramienta inteligente estima la calificación final en el examen "
         "(`exam_score` de 0 a 100) basándose en los hábitos diarios del estudiante, "
         "empleando el modelo de **Regresión Lineal Múltiple** entrenado con un $R^2$ del **89.2%**.")

# 1. Cargar el modelo guardado (Pipeline con MinMaxScaler + Regresión Lineal)
@st.cache_resource
def cargar_modelo():
    # Cargamos el pipeline exportado en el entrenamiento
    return joblib.load('modelo_final.joblib')

try:
    model = cargar_modelo()
except Exception as e:
    st.error(f"❌ No se pudo cargar 'modelo_final.joblib'. Asegúrate de haber ejecutado la celda que lo entrena y exporta. Detalle: {e}")
    st.stop()

# Crear pestañas para organizar la app de forma profesional
tab1, tab2 = st.tabs(["🎯 Simular Estudiante", "📊 Impacto de los Hábitos"])

with tab1:
    st.markdown("#### **Ingresa las actividades cotidianas del estudiante:**")

    # Organizar controles en columnas
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**📚 Horas de Estudio e Intelecto**")
        study_hours = st.slider(
            "Horas de estudio al día:",
            min_value=REGLAS["study_hours_per_day"][0], max_value=REGLAS["study_hours_per_day"][1], value=3.5, step=0.1, help="Promedio de horas dedicadas formalmente al estudio."
        )

        mental_health = st.slider(
            "Nivel de Salud Mental (1-10):",
            min_value=REGLAS["mental_health_rating"][0], max_value=REGLAS["mental_health_rating"][1], value=5, step=1, help="1: Estrés crítico o ansiedad | 10: Excelente bienestar mental."
        )

        sleep_hours = st.slider(
            "Horas de sueño diarias:",
            min_value=REGLAS["sleep_hours"][0], max_value=REGLAS["sleep_hours"][1], value=6.5, step=0.1, help="Cantidad de horas de descanso por la noche."
        )

    with col2:
        st.markdown("**📺 Ocio y Entretenimiento**")
        netflix_hours = st.slider(
            "Horas de Netflix / Streaming:",
            min_value=REGLAS["netflix_hours"][0], max_value=REGLAS["netflix_hours"][1], value=1.8, step=0.1, help="Consumo diario promedio de series o películas."
        )

        social_media = st.slider(
            "Horas en Redes Sociales:",
            min_value=REGLAS["social_media_hours"][0], max_value=REGLAS["social_media_hours"][1], value=2.5, step=0.1, help="Uso de Instagram, TikTok, WhatsApp, etc."
        )

        st.markdown("**🏃 Bienestar Físico**")
        exercise_frequency = st.slider(
            "Frecuencia de ejercicio semanal (días):",
            min_value=REGLAS["exercise_frequency"][0], max_value=REGLAS["exercise_frequency"][1], value=3, step=1, help="Días a la semana en que realiza actividad física por al menos 30 minutos."
        )

    # Regla de consistencia dinámica para advertir al usuario
    suma_horas = study_hours + netflix_hours + social_media + sleep_hours
    if suma_horas > LIMITE_HORAS_DIA:
        st.warning(f"⚠️ **¡Alerta de Tiempo!** Las actividades seleccionadas suman {suma_horas:.1f} horas diarias, excediendo el límite de {LIMITE_HORAS_DIA} horas del día. Intenta ajustar los valores.")

    # Aviso: valores válidos (sección 2.3) pero fuera de lo que el modelo vio al entrenar
    esc = model.named_steps['escala']
    orden = ['study_hours_per_day', 'mental_health_rating', 'netflix_hours',
             'social_media_hours', 'exercise_frequency', 'sleep_hours']
    valores = dict(zip(orden, [study_hours, mental_health, netflix_hours,
                               social_media, exercise_frequency, sleep_hours]))
    fuera_entren = [k for k, mn, mx in zip(orden, esc.data_min_, esc.data_max_)
                    if not (mn <= valores[k] <= mx)]
    if fuera_entren:
        st.info("ℹ️ Algunos valores están fuera del rango que el modelo observó en el entrenamiento "
                f"({', '.join(fuera_entren)}). La estimación es menos confiable.")

    st.markdown("<br>", unsafe_allow_html=True)

    # Botón dinámico centrado con estilo
    if st.button("🔮 Calcular Calificación Estimada", use_container_width=True):
        # Crear el DataFrame con las variables exactamente en el orden que espera el Pipeline
        X_input = pd.DataFrame({
            'study_hours_per_day': [study_hours],
            'mental_health_rating': [mental_health],
            'netflix_hours': [netflix_hours],
            'social_media_hours': [social_media],
            'exercise_frequency': [exercise_frequency],
            'sleep_hours': [sleep_hours]
        })

        try:
            # Realizar predicción y acotar rango matemático lógico
            pred_cruda = model.predict(X_input)[0]
            prediccion = np.clip(pred_cruda, 0, 100)

            # Margen de error típico (RMSE obtenido en test)
            rmse_error = 5.47
            rango_inf = max(0.0, prediccion - rmse_error)
            rango_sup = min(100.0, prediccion + rmse_error)

            # Contenedor de resultado estilizado
            st.markdown("--- ")
            st.markdown("### 🎯 Resultado del Análisis")

            # Mostrar nota en grande con color dinámico según la nota
            if prediccion >= 70:
                color_destaque = "#0B6B6A"  # Teal / Éxito
                comentario = "¡Excelente perfil! Con estos hábitos, el estudiante demuestra un rendimiento óptimo con altas probabilidades de aprobar de forma destacada."
            elif prediccion >= 55:
                color_destaque = "#F0A04B"  # Naranja / Alerta suave
                comentario = "Buen rendimiento, aunque el margen de mejora es considerable. Pequeños ajustes en la reducción de pantallas o incremento de estudio darían un gran salto."
            else:
                color_destaque = "#C0504D"  # Rojo / Alarma
                comentario = "⚠️ **Atención:** El rendimiento se encuentra en zona de riesgo. Es urgente estructurar mejor el plan de estudios y equilibrar las horas de ocio y descanso."

            st.markdown(f"""
                <div class="metric-container">
                    <h3 style='color: {color_destaque}; margin:0;'>Calificación Estimada: <b>{prediccion:.1f} / 100</b></h3>
                    <p style='color: #4A5568; margin-top:5px;'><b>Rango probable de precisión (±RMSE):</b> {rango_inf:.1f} – {rango_sup:.1f} puntos</p>
                </div>
            """, unsafe_allow_html=True)

            st.info(comentario)

            # Mostrar visualmente el puntaje en una barra de progreso
            st.progress(float(prediccion / 100.0))

        except Exception as e:
            st.error(f"Ocurrió un error al procesar los datos para la predicción: {e}")

with tab2:
    st.markdown("#### **¿Cómo afectan tus hábitos a la nota final?**")
    st.markdown("El modelo de **Regresión Lineal Múltiple** nos permite ver directamente el impacto real (coeficientes) de ir del mínimo al máximo de cada hábito en tu nota de examen (escala 0-100):")

    # Tarjetas informativas de coeficientes
    st.markdown("""
        <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 10px;'>
            <div style='background-color: #E6F4F1; padding: 15px; border-radius: 8px;'>
                <h4 style='color:#0B6B6A; margin:0;'>📈 Hábitos Potenciadores</h4>
                <ul style='margin-top: 5px; color: #2C5E5B; font-size:0.95rem;'>
                    <li><b>Horas de Estudio:</b> Sube hasta <b>+80.0 puntos</b></li>
                    <li><b>Salud Mental alta:</b> Sube hasta <b>+17.6 puntos</b></li>
                    <li><b>Calidad de Sueño:</b> Sube hasta <b>+14.0 puntos</b></li>
                    <li><b>Hacer Ejercicio:</b> Sube hasta <b>+7.6 puntos</b></li>
                </ul>
            </div>
            <div style='background-color: #FDF2F2; padding: 15px; border-radius: 8px;'>
                <h4 style='color:#C0504D; margin:0;'>📉 Factores de Desgaste</h4>
                <ul style='margin-top: 5px; color: #7B2F2F; font-size:0.95rem;'>
                    <li><b>Redes Sociales en exceso:</b> Resta hasta <b>-19.8 puntos</b></li>
                    <li><b>Horas de Netflix altas:</b> Resta hasta <b>-12.7 puntos</b></li>
                </ul>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("💡 **Consejo:** Reducir 1 hora de redes sociales y sumarla a 1 hora de sueño o estudio tiene un impacto directo y proporcional en tu promedio estimado.")

# Pie de página
st.markdown("--- ")
st.markdown("<div style='text-align: center; color: #A0AEC0; font-size: 0.8rem;'>SmartAcademy AI • Diseñado con Streamlit y Scikit-Learn</div>", unsafe_allow_html=True)
