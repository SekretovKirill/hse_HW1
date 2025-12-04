import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet

# --- Конфигурация страницы ---
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Car Price Prediction with ElasticNet")

# --- Кэширование модели и scaler ---
@st.cache_resource
def load_model():
    with open("models/elastic_model.pkl", "rb") as f:
        pipeline_data = pickle.load(f)
    model = pipeline_data["model"]
    scaler = pipeline_data["scaler"]
    feature_columns = pipeline_data["feature_names"]
    return model, scaler, feature_columns

model, scaler, feature_columns = load_model()

# --- Функция подготовки данных ---
def prepare_features(df):
    df_proc = df.copy()
    df_proc = df_proc[feature_columns].astype(float)
    return df_proc

# --- Загрузка CSV для EDA и прогноза ---
st.header("Exploratory Data Analysis (EDA) и прогноз")

uploaded_file = st.file_uploader("Загрузите CSV для анализа и прогноза", type=["csv"])

if uploaded_file:
    df_input = pd.read_csv(uploaded_file)
    st.subheader("Загруженные данные")
    st.dataframe(df_input.head())

    # --- EDA ---
    numeric_cols = df_input.select_dtypes(include='number').columns.tolist()
    if numeric_cols:
        st.subheader("Распределение числовых признаков")
        for col in numeric_cols:
            fig, ax = plt.subplots(figsize=(5,3))
            sns.histplot(df_input[col], bins=30, kde=True, ax=ax)
            fig.tight_layout()
            st.pyplot(fig, width='content')

        st.subheader("Корреляционная матрица")
        fig, ax = plt.subplots(figsize=(6,5))
        sns.heatmap(df_input[numeric_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
        fig.tight_layout()
        st.pyplot(fig, width='content')

    # --- Подготовка данных для прогноза ---
    df_pred = prepare_features(df_input)

# --- Визуализация весов модели ---
st.subheader("Веса признаков модели ElasticNet")
coefs = pd.Series(model.coef_, index=feature_columns).sort_values(key=abs, ascending=False)
fig, ax = plt.subplots(figsize=(5,3))
coefs.plot(kind="bar", ax=ax)
ax.set_ylabel("Значения коэффициента")
fig.tight_layout()
st.pyplot(fig, width='content')

# --- Прогноз ---
st.header("Прогноз цены автомобиля")
input_method = st.radio("Выберите способ ввода данных для прогноза", ("CSV файл", "Ручной ввод"))
df_pred = None
if input_method == "CSV файл":
    if uploaded_file:
        df_pred = prepare_features(df_input)
    else:
        st.warning("Сначала нужно загрузить CSV файл для анализа и прогноза!")
elif input_method == "Ручной ввод":
    input_data = {}
    for col in feature_columns:
        val = st.text_input(f"{col}", "")
        input_data[col] = [float(val) if val else 0.0]
    df_pred = pd.DataFrame(input_data)

# Кнопка для предсказания
if st.button("Сделать прогноз"):
    if df_pred is not None:
        X_scaled = scaler.transform(df_pred)
        predictions = model.predict(X_scaled)
        df_pred["Predicted_Price"] = predictions
        st.subheader("Результаты прогноза")
        st.dataframe(df_pred)
    else:
        st.warning("Нет данных для прогноза!")

