import streamlit as st
import pandas as pd
import joblib

# 1. Загружаем сохранённую модель и мета-информацию
@st.cache_resource
def load_artifacts(path: str):
    artifacts = joblib.load(path)
    return artifacts

ARTIFACTS_PATH = "airlines_model.pkl"   # положи файл рядом с этим скриптом
artifacts = load_artifacts(ARTIFACTS_PATH)

model = artifacts["model"]
feature_columns = artifacts["columns"]
airlines = artifacts["airlines"]
airports = artifacts["airports"]

# 2. Описание приложения
st.title("Прогноз своевременности рейса (OnTime)")

st.write(
    """
    Приложение использует обученную модель для прогнозирования,
    придёт ли рейс вовремя (OnTime = 1) или будет задержан (OnTime = 0).
    Укажи значения признаков, использованных при обучении модели.
    """
)

# 3. Ввод признаков пользователем
st.subheader("Входные характеристики рейса")

airline = st.selectbox("Авиакомпания (airline)", airlines)
airport = st.selectbox("Аэропорт (airport)", airports)

ind_ohare = st.selectbox(
    "IndOHare — признак, что аэропорт O'Hare (1 — да, 0 — нет)",
    options=[0, 1],
    index=0
)

ind_delta = st.selectbox(
    "IndDelta — признак, что авиакомпания Delta (1 — да, 0 — нет)",
    options=[0, 1],
    index=0
)

# 4. Формируем DataFrame в том же формате, что и при обучении
input_df_raw = pd.DataFrame(
    {
        "airline": [airline],
        "airport": [airport],
        "IndOHare": [ind_ohare],
        "IndDelta": [ind_delta],
    }
)

# кодирование категориальных переменных так же, как в ноутбуке
X_input = pd.get_dummies(input_df_raw)

# приведение к тому же набору и порядку столбцов, что были при обучении
X_input = X_input.reindex(columns=feature_columns, fill_value=0)

# 5. Предсказание вероятности OnTime = 1
if st.button("Спрогнозировать вероятность OnTime = 1"):
    proba_on_time = model.predict_proba(X_input)[0][1]
    pred_class = int(proba_on_time >= 0.5)

    st.write(f"Вероятность, что рейс будет вовремя (OnTime = 1): **{proba_on_time:.3f}**")

    if pred_class == 1:
        st.success("По мнению модели рейс скорее всего будет вовремя.")
    else:
        st.warning("По мнению модели высок риск задержки рейса.")
