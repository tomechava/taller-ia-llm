import streamlit as st
import tiktoken
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import plotly.express as px
import pandas as pd
from groq import Groq
import time

# ==============================
# CONFIG
# ==============================
st.set_page_config(page_title="LLM Lab", layout="wide")

st.title("🧠 Taller LLM - Explorador Interactivo")

# ==============================
# SIDEBAR
# ==============================
menu = st.sidebar.selectbox(
    "Selecciona módulo",
    [
        "Tokenización",
        "Embeddings",
        "Groq Playground",
    ],
)


# ==============================
# MODELOS (CARGA UNA VEZ)
# ==============================
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


embedding_model = load_embedding_model()


# ==============================
# MÓDULO 1: TOKENIZACIÓN
# ==============================
def tokenizacion():
    st.header("🔤 Laboratorio del Tokenizador")

    texto = st.text_area("Ingresa texto")

    if texto:
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(texto)

        st.subheader("Token IDs")
        st.write(tokens)

        st.subheader("Texto tokenizado")
        decoded = [enc.decode([t]) for t in tokens]

        html_tokens = ""
        for i, tok in enumerate(decoded):
            color = "#e1f5fe" if i % 2 == 0 else "#ffe0b2"
            html_tokens += f"<span style='background-color:{color}; padding:4px; margin:2px'>{tok}</span>"

        st.markdown(html_tokens, unsafe_allow_html=True)

        st.subheader("Métricas")
        col1, col2 = st.columns(2)
        col1.metric("Caracteres", len(texto))
        col2.metric("Tokens", len(tokens))


# ==============================
# MÓDULO 2: EMBEDDINGS
# ==============================
def embeddings():
    st.header("📐 Geometría de Palabras")

    palabras = st.text_input("Palabras separadas por coma", "king, man, woman, queen")

    if palabras:
        lista = [p.strip() for p in palabras.split(",")]

        vectores = embedding_model.encode(lista)

        # Reducción de dimensionalidad
        pca = PCA(n_components=2)
        reduced = pca.fit_transform(vectores)

        df = pd.DataFrame(reduced, columns=["x", "y"])
        df["palabra"] = lista

        fig = px.scatter(df, x="x", y="y", text="palabra", title="Embeddings en 2D")

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Relación Semántica")
        st.markdown(
            """
        En los embeddings, las relaciones semánticas pueden representarse como operaciones vectoriales:
        """
        )

        st.latex(r"king - man + woman \approx queen")

        st.info("Observa si los puntos reflejan esta relación en el plano.")


# ==============================
# MÓDULO 3: GROQ + MÉTRICAS
# ==============================
def groq_module():
    st.header("🤖 Groq Playground + Métricas")

    api_key = st.text_input("Groq API Key", type="password")

    if api_key:
        client = Groq(api_key=api_key)

        col1, col2 = st.columns(2)

        with col1:
            system_prompt = st.text_area(
                "System Prompt",
                "Eres un profesor experto en inteligencia artificial. Explica de forma clara.",
            )

        with col2:
            user_prompt = st.text_area("User Prompt", "Explica qué es un Transformer")

        temperatura = st.slider("Temperatura", 0.0, 1.0, 0.7)
        top_p = st.slider("Top-P", 0.0, 1.0, 0.9)

        if st.button("Generar respuesta"):
            start = time.time()

            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperatura,
                top_p=top_p,
            )

            end = time.time()

            output = response.choices[0].message.content

            st.subheader("Respuesta del modelo")
            st.write(output)

            # ==============================
            # MÉTRICAS
            # ==============================
            input_tokens = response.usage.prompt_tokens
            output_tokens = response.usage.completion_tokens
            total_tokens = response.usage.total_tokens

            tiempo_total = end - start

            tokens_por_segundo = total_tokens / tiempo_total
            tiempo_por_token = (tiempo_total / total_tokens) * 1000

            st.subheader("📊 Métricas de rendimiento")

            col1, col2, col3 = st.columns(3)

            col1.metric("Input Tokens", input_tokens)
            col2.metric("Output Tokens", output_tokens)
            col3.metric("Total Tokens", total_tokens)

            col4, col5 = st.columns(2)

            col4.metric("Tokens/seg", f"{tokens_por_segundo:.2f}")
            col5.metric("ms por token", f"{tiempo_por_token:.2f}")


# ==============================
# ROUTER
# ==============================
if menu == "Tokenización":
    tokenizacion()

elif menu == "Embeddings":
    embeddings()

elif menu == "Groq Playground":
    groq_module()
