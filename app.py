import os
import math
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error

try:
    import firebase_admin
    from firebase_admin import credentials, firestore
    FIREBASE_AVAILABLE = True
except Exception:
    FIREBASE_AVAILABLE = False

try:
    from google import genai
    GENAI_AVAILABLE = True
except Exception:
    GENAI_AVAILABLE = False


st.set_page_config(
    page_title="Smart STEM Assistant — Физика & ML",
    page_icon="🌡️",
    layout="wide",
)


# ----------------------------
# 1. Физикалық формулалар және синтетикалық деректер генераторы
# ----------------------------
def calc_dew_point(temp_c: float, humidity_pct: float) -> float:
    """Магнус-Тетенс формуласы бойынша шық нүктесін (°C) есептеу."""
    a, b = 17.27, 237.7
    rh = max(min(float(humidity_pct), 100.0), 1.0)
    alpha = ((a * float(temp_c)) / (b + float(temp_c))) + math.log(rh / 100.0)
    return round((b * alpha) / (a - alpha), 2)


def classify_ground_truth(temp_c: float, humidity_pct: float) -> str:
    if 20.0 <= temp_c <= 24.0 and 40.0 <= humidity_pct <= 60.0:
        return "Оңтайлы"
    elif temp_c > 24.0 and humidity_pct < 40.0:
        return "Құрғақ және ыстық"
    elif temp_c < 20.0 and humidity_pct > 60.0:
        return "Ылғалды және салқын"
    else:
        return "Сыни ауытқу"


@st.cache_data
def load_or_create_datasets():
    if os.path.exists("microclimate_train.csv") and os.path.exists("microclimate_test.csv"):
        return pd.read_csv("microclimate_train.csv"), pd.read_csv("microclimate_test.csv")

    def _build(n_rows, seed):
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(n_rows):
            mode = i % 4
            time_min = int(rng.choice([0, 5, 10, 15, 20, 25, 30]))
            if mode == 0:
                T = round(float(rng.uniform(20.2, 23.8)), 1)
                RH = round(float(rng.uniform(41.0, 59.0)), 1)
                vent = int(rng.choice([0, 1]))
            elif mode == 1:
                T = round(float(rng.uniform(24.5, 30.0)), 1)
                RH = round(float(rng.uniform(20.0, 39.0)), 1)
                vent = 0
            elif mode == 2:
                T = round(float(rng.uniform(15.0, 19.6)), 1)
                RH = round(float(rng.uniform(62.0, 85.0)), 1)
                vent = 1
            else:
                if rng.random() < 0.5:
                    T = round(float(rng.uniform(25.0, 29.5)), 1)
                    RH = round(float(rng.uniform(63.0, 82.0)), 1)
                else:
                    T = round(float(rng.uniform(15.0, 19.5)), 1)
                    RH = round(float(rng.uniform(22.0, 38.0)), 1)
                vent = int(rng.choice([0, 1]))
            dp = calc_dew_point(T, RH)
            next_T = round(
                (T - 0.14 * (T - 19.0) if vent == 1 else T + 0.08 * (26.0 - T)) + float(rng.normal(0, 0.25)),
                1,
            )
            rows.append({
                "time_min": time_min,
                "temp_c": T,
                "humidity_pct": RH,
                "ventilation": vent,
                "dew_point_c": dp,
                "next_temp_10min_c": next_T,
                "regime_label": classify_ground_truth(T, RH),
            })
        return pd.DataFrame(rows)

    return _build(120, 42), _build(36, 99)


# ----------------------------
# 2. Машиналық оқыту модельдерін оқыту (ML модулі)
# ----------------------------
@st.cache_resource
def train_ml_models(train_df: pd.DataFrame, test_df: pd.DataFrame):
    features = ["temp_c", "humidity_pct", "ventilation", "dew_point_c"]
    X_train = train_df[features]
    y_train_cls = train_df["regime_label"]
    y_train_reg = train_df["next_temp_10min_c"]

    X_test = test_df[features]
    y_test_cls = test_df["regime_label"]
    y_test_reg = test_df["next_temp_10min_c"]

    clf = RandomForestClassifier(n_estimators=120, random_state=42)
    clf.fit(X_train, y_train_cls)

    reg = GradientBoostingRegressor(random_state=42)
    reg.fit(X_train, y_train_reg)

    acc = round(accuracy_score(y_test_cls, clf.predict(X_test)) * 100, 1)
    mae = round(mean_absolute_error(y_test_reg, reg.predict(X_test)), 2)
    return clf, reg, acc, mae


# ----------------------------
# 3. Бұлттық және жергілікті дерекқор (Firebase Firestore + SQLite fallback)
# ----------------------------
def get_firestore_client():
    if not FIREBASE_AVAILABLE:
        return None
    try:
        if not firebase_admin._apps:
            if "firebase_service_account" in st.secrets:
                cred_dict = dict(st.secrets["firebase_service_account"])
                cred = credentials.Certificate(cred_dict)
                firebase_admin.initialize_app(cred)
            else:
                return None
        return firestore.client()
    except Exception:
        return None


def init_sqlite():
    conn = sqlite3.connect("stem_cloud_local.db")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_code TEXT,
            scenario_name TEXT,
            hypothesis TEXT,
            delta_t REAL,
            delta_rh REAL,
            dew_point REAL,
            ml_regime TEXT,
            pred_next_t REAL,
            draft_conclusion TEXT,
            ai_question TEXT,
            revised_conclusion TEXT,
            engineering_solution TEXT,
            rubric_score INTEGER,
            created_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def save_submission(record: dict) -> str:
    db = get_firestore_client()
    if db is not None:
        try:
            db.collection("stem_microclimate_submissions").add(record)
            return "Firebase Cloud Firestore"
        except Exception:
            pass

    conn = init_sqlite()
    cols = list(record.keys())
    placeholders = ", ".join(["?"] * len(cols))
    conn.execute(
        f"INSERT INTO submissions ({', '.join(cols)}) VALUES ({placeholders})",
        [record[c] for c in cols],
    )
    conn.commit()
    conn.close()
    return "SQLite (Бұлттық қосымшаның резервтік ДҚ)"


def load_submissions() -> pd.DataFrame:
    db = get_firestore_client()
    if db is not None:
        try:
            docs = db.collection("stem_microclimate_submissions").stream()
            items = [d.to_dict() for d in docs]
            if items:
                return pd.DataFrame(items)
        except Exception:
            pass

    conn = init_sqlite()
    df = pd.read_sql_query("SELECT * FROM submissions ORDER BY id DESC", conn)
    conn.close()
    return df


# ----------------------------
# 4. ЖИ-көмекші: рубрикалық тексеру және зерттеу бойынша сұрақ-жауап
# ----------------------------
def evaluate_stem_conclusion(
    conclusion: str,
    delta_t: float,
    delta_rh: float,
    dew_point: float,
    ml_regime: str,
    vent_mode: str,
) -> dict:
    text = (conclusion or "").strip()
    lower = text.lower()

    has_comparison = any(
        w in lower
        for w in ["салыстыр", "қарағанда", "өзгер", "төменде", "жоғарыла", "өсті", "азайд", "айырма", "бұрын", "кейін"]
    )
    has_numbers = any(ch.isdigit() for ch in text)
    has_context = any(
        w in lower
        for w in ["желдет", "температура", "ылғал", "шық нүктесі", "бөлме", "режим", "ауа", "t", "rh"]
    )

    score = int(has_comparison) + int(has_numbers) + int(has_context)

    if not text:
        fallback_q = "Қорытынды жазу үшін алдымен тәжірибеде температура мен ылғалдылық қалай өзгергенін бір сөйлеммен сипаттаңыз."
    elif not has_numbers:
        fallback_q = (
            f"Тәжірибе барысында температура {delta_t:+.1f} °C, ал ылғалдылық {delta_rh:+.1f}% өзгерді және шық нүктесі {dew_point} °C болды. "
            "Осы нақты сандық мәндерді қорытындыңызға қосып, тұжырымыңызды қалай дәлелдейсіз?"
        )
    elif not has_comparison:
        fallback_q = (
            "Бастапқы және соңғы өлшемдерді (немесе желдету режиміне дейінгі және кейінгі күйді) тікелей салыстырып, қай жағдай тиімдірек болғанын нақтылаңыз."
        )
    elif not has_context:
        fallback_q = (
            f"Алынған сандық өзгерістерді тәжірибе шартымен («{vent_mode}») және ML-модель анықтаған «{ml_regime}» режимімен қалай байланыстырасыз?"
        )
    else:
        fallback_q = (
            "Өте жақсы дәлелденген қорытынды! Енді осы физикалық деректерге сүйеніп, микроклиматты тұрақтандыру үшін қандай нақты инженерлік шешім ұсынасыз?"
        )

    api_key = None
    try:
        if "GEMINI_API_KEY" in st.secrets:
            api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    ai_source = "Рубрикалық талдау модулі (Автономды)"
    question = fallback_q

    if GENAI_AVAILABLE and api_key and text:
        try:
            client = genai.Client(api_key=api_key)
            prompt = (
                "Сен физика және STEM пәнінің ЖИ-көмекшісісің. Дайын жауап БЕРМЕ. "
                "Оқушының қорытындысын 3 критерий бойынша тексер: "
                "1) салыстыру бар ма, 2) сандық дәлел (ΔT, ΔRH, шық нүктесі) бар ма, 3) тәжірибе шартымен байланыс бар ма. "
                f"Деректер: ΔT={delta_t:+.1f}°C, ΔRH={delta_rh:+.1f}%, шық нүктесі={dew_point}°C, ML-режим={ml_regime}, шарт={vent_mode}. "
                f"Оқушы қорытындысы: «{text}». "
                "Жетіспейтін бір бөлікті толықтыруға көмектесетін ТЕК БІР қысқа бағыттаушы сұрақ жаз (қазақ тілінде, 1-2 сөйлем)."
            )
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            if resp and resp.text:
                question = resp.text.strip()
                ai_source = "Gemini AI + Рубрикалық бақылау"
        except Exception:
            pass

    return {
        "has_comparison": has_comparison,
        "has_numbers": has_numbers,
        "has_context": has_context,
        "score": score,
        "question": question,
        "ai_source": ai_source,
    }


def answer_student_topic_question(
    user_question: str,
    delta_t: float,
    delta_rh: float,
    dew_point: float,
    ml_regime: str,
    pred_next_t: float,
    vent_mode: str,
) -> dict:
    """
    Қазақша-орысша аралас, қате жазылған немесе анықтауыш (қандай?, қай?),
    толықтауыш (нені?, немен?) және пысықтауыш (неге?, қалай?, қашан?, қайда?)
    сұрақтарды тақырып аясында танып, нақты жауап береді және зерттеуге бағыттайды.
    Бөгде сұрақ болса — сыпайы түрде зерттеу тақырыбына қайтарады.
    """
    q = (user_question or "").strip()
    if not q:
        return {
            "in_scope": True,
            "source": "Жүйе",
            "answer": "Микроклимат, температура, ылғалдылық, шық нүктесі немесе ML-модель бойынша сұрағыңызды жазыңыз (қазақша немесе аралас жаза берсеңіз болады).",
        }

    lower_q = q.lower()
    topic_terms = [
        "темп", "жылу", "тепло", "жар", "ыстық", "суық", "салқын", "холод",
        "ылғал", "влаж", "су бу", "пар", "булан", "испар", "конденс",
        "шық", "роса", "точка росы", "dew",
        "желдет", "проветр", "вентил", "вытяж", "ауа", "воздух", "микроклимат",
        "бөлме", "комнат", "кабинет", "сынып", "класс", "зертхана", "лаборатор",
        "датчик", "сенсор", "өлше", "измер", "кесте", "таблиц", "график", "диаграм",
        "дерек", "данн", "мән", "значен", "дельта", "delta", "айырма", "разниц",
        "гипотез", "болжам", "прогноз", "қорытынды", "вывод", "инженер", "решен",
        "stem", "физик", "физич", "оңтайл", "оптим", "сыни", "критич", "норма",
        "модел", "машин", "оқыт", "обучен", "регресс", "классиф", "режим", "алгоритм",
        "минут", "мин", "уақыт", "врем", "қор", "запас", "тәжірибе", "зерттеу",
        "опыт", "эксперимент"
    ]
    is_on_topic = any(term in lower_q for term in topic_terms)

    if not is_on_topic:
        fallback_ans = (
            f"Бұл сұрақ қазіргі микроклимат пен STEM-зерттеу тақырыбынан тыс. "
            f"Зерттеуге қайта оралайық: қазіргі өлшемде ΔT = {delta_t:+.1f} °C, ΔRH = {delta_rh:+.1f}% және ML-режим — «{ml_regime}». "
            f"Осы деректерге сүйеніп, қандай қорытынды немесе инженерлік шешім ұсынасыз?"
        )
    elif any(k in lower_q for k in ["шық", "роса", "точка росы", "конденс"]):
        fallback_ans = (
            f"Шық нүктесі (Td) — ауадағы су буы қанығып, конденсат түзіле бастайтын температура; бұл өлшемде Td = {dew_point} °C. "
            f"Егер беттің температурасы {dew_point} °C-қа дейін немесе одан төмен түссе, ылғал/конденсат пайда болуы мүмкін. "
            f"Зерттеуге оралайық: ΔT={delta_t:+.1f} °C және ΔRH={delta_rh:+.1f}% өзгерісі шық нүктесіне қалай әсер етті?"
        )
    elif any(k in lower_q for k in ["ылғал", "влаж"]):
        fallback_ans = (
            f"Салыстырмалы ылғалдылық температура мен ауа алмасу шартына байланысты өзгереді: "
            f"қазіргі өлшемде ΔRH = {delta_rh:+.1f}% ({vent_mode}), ал оңтайлы деңгей әдетте 40–60% шамасында қарастырылады. "
            f"Зерттеуге оралайық: бұл өзгеріс сіздің гипотезаңызды растай ма?"
        )
    elif any(k in lower_q for k in ["модел", "машин", "болжам", "прогноз", "режим"]):
        fallback_ans = (
            f"ML-модель температура, ылғалдылық, желдету күйі және шық нүктесі негізінде "
            f"режимді «{ml_regime}» деп анықтап, +10 минутқа температураны шамамен {pred_next_t} °C деп болжайды. "
            f"Зерттеуге оралайық: кестедегі нақты өлшемдер осы болжамға сәйкес келе ме?"
        )
    else:
        fallback_ans = (
            f"Зерттеу шарты («{vent_mode}») бойынша температура өзгерісі ΔT = {delta_t:+.1f} °C, ылғалдылық өзгерісі ΔRH = {delta_rh:+.1f}%, "
            f"шық нүктесі Td = {dew_point} °C, ал ML-модель анықтаған режим — «{ml_regime}». "
            f"Зерттеуді жалғастырайық: осы мәндерді салыстырып, қандай дәлелді қорытынды жасар едіңіз?"
        )

    api_key = None
    try:
        if "GEMINI_API_KEY" in st.secrets:
            api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    source = "Тақырыптық ЖИ-кеңесші (Автономды)"
    answer = fallback_ans

    if GENAI_AVAILABLE and api_key:
        try:
            client = genai.Client(api_key=api_key)
            prompt = (
                "Сен STEM және физика зертханасының ЖИ-көмекшісісің. Оқушы сұрақты қазақша, орысша немесе араластырып, "
                "қысқа не қате жазса да түсін және түсінікті ҚАЗАҚ ТІЛІНДЕ жауап бер.\n"
                f"Ағымдағы зерттеу контексті: бөлме микроклиматы (температура, салыстырмалы ылғалдылық, шық нүктесі, желдету), "
                f"ΔT={delta_t:+.1f}°C, ΔRH={delta_rh:+.1f}%, шық нүктесі={dew_point}°C, ML-режим={ml_regime}, +10 мин болжам={pred_next_t}°C, шарт={vent_mode}.\n"
                "Ереже:\n"
                "1) Егер сұрақ физика, микроклимат, температура, ылғалдылық, шық нүктесі, желдету, ML-модель, график немесе зерттеуге қатысты болса "
                "(қандай?, қай?, нені?, немен?, неге?, неліктен?, қалай?, қашан?, қайда? және орысша баламалары) — "
                "нақты, түсінікті әрі ғылыми дұрыс жауап бер және соңында зерттеуді жалғастыруға 1 қысқа бағыттаушы сұрақ қой.\n"
                "2) Егер сұрақ зерттеу тақырыбына мүлде қатыссыз бөгде сұрақ болса — сыпайы түрде тақырыптан тыс екенін айт және оқушыны "
                "микроклимат зерттеуіне (деректерді талдауға, қорытынды жазуға немесе инженерлік шешім ұсынуға) қайтар.\n"
                f"Оқушының сұрағы: «{q}»"
            )
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            if resp and resp.text:
                answer = resp.text.strip()
                source = "Gemini AI (Тақырыптық бақылаумен)"
        except Exception:
            pass

    return {"in_scope": is_on_topic, "source": source, "answer": answer}


# ----------------------------
# 5. Интерфейс
# ----------------------------
train_df, test_df = load_or_create_datasets()
clf_model, reg_model, test_acc, test_mae = train_ml_models(train_df, test_df)

st.title("🌡️ Smart STEM Assistant: Бөлме микроклиматын зерттеу (AI + Cloud)")
st.caption(
    "7М01525 – STEM білім беру | Машиналық оқыту (ML), ЖИ-көмекші және бұлттық технологиялар негізінде STEM-құзыреттіліктерді дамыту платформасы"
)

with st.sidebar:
    st.header("⚙️ Платформа күйі")
    db_status = "Firebase Cloud Firestore" if get_firestore_client() is not None else "Резервтік бұлттық SQLite ДҚ"
    st.success(f"Дерекқор: **{db_status}**")
    st.info(f"ML-модель дәлдігі (Test, n={len(test_df)}): **{test_acc}%** | MAE: **{test_mae} °C**")
    st.markdown("---")
    st.markdown("**STEM-құзыреттіліктер маршруты:**")
    st.markdown("- **S (Science):** Болжам құру және айнымалыларды бақылау")
    st.markdown("- **T (Technology):** Цифрлық өлшемдер мен ML-талдау")
    st.markdown("- **M (Mathematics):** ΔT, ΔRH және шық нүктесін есептеу")
    st.markdown("- **E (Engineering):** Микроклиматты оңтайландыру шешімі")

tab_student, tab_teacher, tab_ml = st.tabs(
    ["🧑‍🎓 Білім алушы модулі (STEM маршрут)", "👩‍🏫 Оқытушы панелі & Дерекқор", "📊 ML-модель және Тестілеу"]
)

with tab_student:
    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        st.subheader("1-қадам (S — Science): Зерттеу шарты және болжам")
        student_code = st.text_input("Шартты білім алушы коды (дербес дерексіз)", value="STEM-01")
        preset = st.selectbox(
            "Демо-сценарийді таңдаңыз немесе өз дерегіңізді енгізіңіз:",
            [
                "Мысал 1: Желдету қосылған бөлме (Оңтайлы күйге өту)",
                "Мысал 2: Жабық ыстық сынып бөлмесі (Құрғақ және ыстық)",
                "Мысал 3: Ылғалды салқын зертхана (Шық нүктесіне жақын)",
                "Өз CSV файлын жүктеу",
            ],
        )

        hypothesis = st.text_area(
            "Сіздің ғылыми болжамыңыз (Гипотеза):",
            value="Егер бөлмені 20 минут желдетсек, температура төмендеп, салыстырмалы ылғалдылық оңтайлы деңгейге (40–60%) жақындайды.",
            height=75,
        )

        st.subheader("2-қадам (T & M): Өлшем деректерін енгізу")
        if preset == "Өз CSV файлын жүктеу":
            uploaded = st.file_uploader("CSV файл жүктеңіз (бағандар: time_min, temp_c, humidity_pct, ventilation)", type=["csv"])
            if uploaded is not None:
                exp_df = pd.read_csv(uploaded)
            else:
                exp_df = pd.DataFrame(
                    [
                        {"time_min": 0, "temp_c": 26.5, "humidity_pct": 32.0, "ventilation": 0},
                        {"time_min": 10, "temp_c": 23.1, "humidity_pct": 44.0, "ventilation": 1},
                        {"time_min": 20, "temp_c": 21.6, "humidity_pct": 51.0, "ventilation": 1},
                    ]
                )
        elif "Мысал 1" in preset:
            exp_df = pd.DataFrame(
                [
                    {"time_min": 0, "temp_c": 26.5, "humidity_pct": 32.0, "ventilation": 0},
                    {"time_min": 5, "temp_c": 24.8, "humidity_pct": 38.5, "ventilation": 1},
                    {"time_min": 10, "temp_c": 23.1, "humidity_pct": 44.0, "ventilation": 1},
                    {"time_min": 15, "temp_c": 22.2, "humidity_pct": 48.5, "ventilation": 1},
                    {"time_min": 20, "temp_c": 21.6, "humidity_pct": 51.0, "ventilation": 1},
                ]
            )
        elif "Мысал 2" in preset:
            exp_df = pd.DataFrame(
                [
                    {"time_min": 0, "temp_c": 25.0, "humidity_pct": 36.0, "ventilation": 0},
                    {"time_min": 10, "temp_c": 26.4, "humidity_pct": 31.0, "ventilation": 0},
                    {"time_min": 20, "temp_c": 27.8, "humidity_pct": 27.5, "ventilation": 0},
                ]
            )
        else:
            exp_df = pd.DataFrame(
                [
                    {"time_min": 0, "temp_c": 18.2, "humidity_pct": 68.0, "ventilation": 1},
                    {"time_min": 10, "temp_c": 17.1, "humidity_pct": 74.0, "ventilation": 1},
                    {"time_min": 20, "temp_c": 16.4, "humidity_pct": 79.0, "ventilation": 1},
                ]
            )

        edited_df = st.data_editor(exp_df, num_rows="dynamic", use_container_width=True)

    with col_right:
        st.subheader("3-қадам: Математикалық есептеулер және ML-болжам")

        if edited_df.isnull().any().any() or len(edited_df) < 2:
            st.error("⚠️ Кестеде бос мәндер бар немесе өлшемдер саны 2-ден аз. Барлық өрістерді толтырыңыз.")
        else:
            edited_df = edited_df.sort_values("time_min").reset_index(drop=True)
            t_start, t_end = float(edited_df["temp_c"].iloc[0]), float(edited_df["temp_c"].iloc[-1])
            rh_start, rh_end = float(edited_df["humidity_pct"].iloc[0]), float(edited_df["humidity_pct"].iloc[-1])
            vent_last = int(edited_df["ventilation"].iloc[-1])

            delta_t = round(t_end - t_start, 2)
            delta_rh = round(rh_end - rh_start, 2)
            dew_point = calc_dew_point(t_end, rh_end)
            dp_margin = round(t_end - dew_point, 2)

            X_curr = pd.DataFrame(
                [{"temp_c": t_end, "humidity_pct": rh_end, "ventilation": vent_last, "dew_point_c": dew_point}]
            )
            ml_regime = clf_model.predict(X_curr)[0]
            ml_proba = round(float(np.max(clf_model.predict_proba(X_curr))) * 100, 1)
            pred_next_t = round(float(reg_model.predict(X_curr)[0]), 1)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("ΔT (Температура)", f"{delta_t:+.1f} °C", f"Соңғы: {t_end} °C")
            m2.metric("ΔRH (Ылғалдылық)", f"{delta_rh:+.1f}%", f"Соңғы: {rh_end}%")
            m3.metric("Шық нүктесі (Td)", f"{dew_point} °C", f"Қор: {dp_margin} °C")
            m4.metric("ML-болжам (+10 мин)", f"{pred_next_t} °C", f"{ml_regime} ({ml_proba}%)")

            fig, ax1 = plt.subplots(figsize=(7, 3.1))
            ax1.plot(edited_df["time_min"], edited_df["temp_c"], marker="o", color="#d9534f", label="Температура (°C)")
            ax1.set_xlabel("Уақыт (мин)")
            ax1.set_ylabel("Температура (°C)", color="#d9534f")
            ax2 = ax1.twinx()
            ax2.plot(edited_df["time_min"], edited_df["humidity_pct"], marker="s", linestyle="--", color="#0275d8", label="Ылғалдылық (%)")
            ax2.set_ylabel("Ылғалдылық (%)", color="#0275d8")
            plt.title("Уақыт бойынша температура мен ылғалдылық динамикасы")
            fig.tight_layout()
            st.pyplot(fig)

            vent_text = "Желдету қосулы (1)" if vent_last == 1 else "Желдету өшірулі (0)"

            st.subheader("💬 ЖИ-көмекшіге зерттеу бойынша сұрақ қою")
            student_q = st.text_input(
                "Тақырыпқа қатысты сұрағыңызды жазыңыз (қандай?, неге?, қалай?, нені?, немен? — қазақша немесе аралас):",
                placeholder="Сұрағыңызды енгізіңіз...",
            )
            if st.button("💡 ЖИ-көмекшіден жауап алу"):
                st.session_state["student_qa"] = answer_student_topic_question(
                    student_q, delta_t, delta_rh, dew_point, ml_regime, pred_next_t, vent_text
                )

            if "student_qa" in st.session_state:
                qa = st.session_state["student_qa"]
                if qa["in_scope"]:
                    st.success("**ЖИ-көмекші (" + qa["source"] + "):**\n\n" + qa["answer"])
                else:
                    st.warning("**ЖИ-көмекші (" + qa["source"] + "):**\n\n" + qa["answer"])

            st.subheader("4-қадам: Қорытынды жазу және ЖИ-көмекшінің рубрикалық кері байланысы")
            draft_conclusion = st.text_area(
                "Бастапқы қорытындыңыз (деректерге сүйеніп жазыңыз):",
                value="Желдетуден кейін бөлмедегі ауа жақсарды, температура төмендеп, ылғалдылық қалыпқа келді.",
                height=75,
            )

            if st.button("🤖 ЖИ-көмекшіден рубрикалық тексеру алу", type="primary"):
                st.session_state["ai_feedback"] = evaluate_stem_conclusion(
                    draft_conclusion, delta_t, delta_rh, dew_point, ml_regime, vent_text
                )

            if "ai_feedback" in st.session_state:
                fb = st.session_state["ai_feedback"]
                st.info("**ЖИ бағыттаушы сұрағы (" + fb["ai_source"] + "):**\n\n" + fb["question"])
                c1, c2, c3 = st.columns(3)
                c1.write(f"{'✅' if fb['has_comparison'] else '❌'} Салыстыру белгісі")
                c2.write(f"{'✅' if fb['has_numbers'] else '❌'} Сандық дәлел (ΔT, ΔRH)")
                c3.write(f"{'✅' if fb['has_context'] else '❌'} Тәжірибе шартымен байланыс")

            st.subheader("5-қадам (E — Engineering): Түзетілген қорытынды және инженерлік шешім")
            revised_conclusion = st.text_area(
                "ЖИ сұрағынан кейінгі түзетілген қорытынды:",
                value="",
                placeholder="Мысалы: 20 минут желдету нәтижесінде температура 26.5 °C-тан 21.6 °C-қа дейін (-4.9 °C) төмендеді, ал ылғалдылық +19.0% өсіп 51.0%-ға жетті...",
                height=75,
            )
            engineering_solution = st.text_input(
                "Инженерлік шешім (микроклиматты басқару ұсынысы):",
                placeholder="Мысалы: Температура 24 °C-тан асқанда автоматты желдету клапанын іске қосу...",
            )

            if st.button("☁️ Нәтижені бұлттық дерекқорға сақтау"):
                final_eval = evaluate_stem_conclusion(
                    revised_conclusion if revised_conclusion.strip() else draft_conclusion,
                    delta_t,
                    delta_rh,
                    dew_point,
                    ml_regime,
                    vent_text,
                )
                storage_used = save_submission(
                    {
                        "student_code": student_code,
                        "scenario_name": preset,
                        "hypothesis": hypothesis,
                        "delta_t": delta_t,
                        "delta_rh": delta_rh,
                        "dew_point": dew_point,
                        "ml_regime": ml_regime,
                        "pred_next_t": pred_next_t,
                        "draft_conclusion": draft_conclusion,
                        "ai_question": final_eval["question"],
                        "revised_conclusion": revised_conclusion,
                        "engineering_solution": engineering_solution,
                        "rubric_score": final_eval["score"],
                        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    }
                )
                st.success(f"Жұмыс сәтті сақталды! Сақтау орны: **{storage_used}** | Рубрика ұпайы: **{final_eval['score']}/3**")

with tab_teacher:
    st.subheader("👩‍🏫 Оқытушы панелі: Білім алушылардың прогресін бақылау")
    st.write("Бұл бөлім оқытушыға бастапқы және түзетілген қорытындыларды салыстырып, қай топқа қосымша педагогикалық қолдау керектігін анықтауға мүмкіндік береді.")
    subs_df = load_submissions()
    if subs_df.empty:
        st.warning("Әзірге сақталған жауаптар жоқ. Білім алушы модулінен бір мысалды сақтап көріңіз.")
    else:
        st.dataframe(subs_df, use_container_width=True)
        low_score = subs_df[subs_df["rubric_score"] < 3]
        if not low_score.empty:
            st.warning(
                f"Педагогикалық ұсыныс: {len(low_score)} жұмыста сандық дәлел немесе шартпен байланыс толық емес. "
                "Бұл білім алушыларға бір айнымалыны тұрақты ұстап, ΔT және ΔRH мәндерін кестемен салыстыру тапсырмасын беру ұсынылады."
            )

with tab_ml:
    st.subheader("📊 ML-модель архитектурасы және тәуелсіз тестілеу нәтижелері")
    st.markdown(
        f"""
- **Оқыту деректер жиыны (`microclimate_train.csv`):** {len(train_df)} жазба (модельді оқытуға ғана қолданылды).
- **Тәуелсіз тестілеу жиыны (`microclimate_test.csv`):** {len(test_df)} жазба (оқытуға қатыспаған жаңа деректер).
- **Классификация моделі (`RandomForestClassifier`):** Тест дәлдігі = **{test_acc}%**.
- **Регрессия моделі (`GradientBoostingRegressor`):** +10 мин температура болжамының орташа абсолюттік қатесі (MAE) = **{test_mae} °C**.
        """
    )
    c_a, c_b = st.columns(2)
    with c_a:
        st.markdown("**Оқыту деректерінің үлгісі (алғашқы 8 жол):**")
        st.dataframe(train_df.head(8), use_container_width=True)
    with c_b:
        st.markdown("**Тәуелсіз тест деректерінің үлгісі (алғашқы 8 жол):**")
        st.dataframe(test_df.head(8), use_container_width=True)
