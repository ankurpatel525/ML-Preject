import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import chardet
import sqlite3

# ---------------- Page config ----------------
st.set_page_config(page_title="Sentiment Analysis on Product Reviews", layout="wide")

# ---------------- Database Setup ----------------
conn = sqlite3.connect("users.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT,
    email TEXT,
    password TEXT
)
""")
conn.commit()

# ---------------- Modern Blue Premium UI ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #1e3a8a, #1d4ed8);
    color: #e5e7eb;
}
.glow {
  font-size: 48px;
  font-weight: bold;
  text-align: center;
  color: #dbeafe;
  animation: glow 2s ease-in-out infinite alternate;
}
@keyframes glow {
  from { text-shadow: 0 0 8px #3b82f6; }
  to { text-shadow: 0 0 20px #60a5fa; }
}
textarea {
    background: rgba(255,255,255,0.08) !important;
    border-radius: 12px !important;
    border: 1px solid #3b82f6 !important;
    color: white !important;
    backdrop-filter: blur(8px);
}
.stButton>button {
    background: linear-gradient(90deg, #2563eb, #3b82f6);
    color: white;
    border-radius: 10px;
    font-size: 16px;
    padding: 10px 22px;
    border: none;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #1d4ed8, #2563eb);
}
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 12px;
    border: 2px dashed #60a5fa;
    backdrop-filter: blur(8px);
}
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 12px;
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.2);
}
</style>

<h1 class="glow">🛒 Sentiment Analysis on Product Reviews</h1>
""", unsafe_allow_html=True)

# ---------------- Login Session ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user" not in st.session_state:
    st.session_state.user = ""
if "email" not in st.session_state:
    st.session_state.email = ""
if "show_profile" not in st.session_state:
    st.session_state.show_profile = False

# ---------------- Avatar + Account UI ----------------
colA, colB = st.columns([1,8])

with colA:
    if st.session_state.logged_in:
        letter = st.session_state.user[0].upper()
        st.markdown(f"""
        <div style="
        width:55px;height:55px;border-radius:50%;
        background:#3b82f6;color:white;
        display:flex;align-items:center;
        justify-content:center;
        font-size:26px;font-weight:bold;
        box-shadow:0 0 12px #60a5fa;">
        {letter}
        </div>
        """, unsafe_allow_html=True)

with colB:
    if not st.session_state.logged_in:
        username = st.text_input("Create Username")
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")

        if st.button("Create Account"):
            if username and email and password:

                # Save user to database
                cursor.execute(
                    "INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
                    (username, email, password)
                )
                conn.commit()

                st.session_state.logged_in = True
                st.session_state.user = username
                st.session_state.email = email
                st.rerun()
            else:
                st.warning("Please fill all fields")

# -------- Lock app until login --------
if not st.session_state.logged_in:
    st.stop()

# ---------------- Profile + Logout ----------------
if st.button("👤 Profile View"):
    st.session_state.show_profile = True

if st.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.user = ""
    st.session_state.email = ""
    st.rerun()

# ---------------- Profile Popup ----------------
if st.session_state.show_profile:
    st.subheader("👤 User Profile")
    st.info(f"Username: {st.session_state.user}\nEmail: {st.session_state.email}")
    if st.button("Close Profile"):
        st.session_state.show_profile = False

# ---------------- Load model ----------------
try:
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    model = joblib.load("sentiment_model.pkl")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ---------------- Sentiment Mapping ----------------
def map_sentiment(pred):
    if pred == 1:
        return "Positive"
    elif pred == -1:
        return "Negative"
    else:
        return "Neutral"

# ---------------- Performance Logic ----------------
def product_suggestion(pos, neu, neg):
    total = pos + neu + neg
    if total == 0:
        return "⚠️ No reviews available.", "gray"

    pos_pct = (pos / total) * 100
    neg_pct = (neg / total) * 100

    if pos_pct >= 70:
        return "✅ Excellent performance. Strongly recommended.", "green"
    elif pos_pct >= 40 and neg_pct < 30:
        return "👍 Good performance with positive feedback.", "orange"
    elif neg_pct >= 40:
        return "❌ Poor performance. Needs improvement.", "red"
    else:
        return "🔄 Mixed reviews. Check before buying.", "blue"

# ---------------- Single Review Prediction ----------------
st.subheader("💬 Analyze Your Own Review")
user_input = st.text_area("Enter text here:")

if st.button("Analyze Sentiment"):
    if user_input.strip():
        vec = vectorizer.transform([user_input])
        pred = model.predict(vec)[0]
        st.success(f"Sentiment: {map_sentiment(pred)}")
    else:
        st.warning("Please enter some text!")

# ---------------- File Upload ----------------
uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])

if uploaded_file is not None:
    rawdata = uploaded_file.read()
    uploaded_file.seek(0)
    encoding = chardet.detect(rawdata)["encoding"] or "utf-8-sig"
    df = pd.read_csv(uploaded_file, encoding=encoding, sep=None, engine="python")
    df.columns = df.columns.str.strip().str.lower()

    required_cols = ["product_name", "review"]
    if not all(col in df.columns for col in required_cols):
        st.error(f"CSV must contain columns: {required_cols}")
        st.stop()

    products = df["product_name"].dropna().unique()
    selected_product = st.selectbox("Select Product", products)

    product_df = df[df["product_name"] == selected_product].reset_index(drop=True)

    st.subheader(f"Reviews for: {selected_product} ({len(product_df)} reviews)")

    if not product_df.empty:
        reviews = product_df["review"].fillna("").astype(str)
        vectors = vectorizer.transform(reviews)
        predictions = model.predict(vectors)
        product_df["predicted_sentiment"] = [map_sentiment(p) for p in predictions]

        counts = product_df["predicted_sentiment"].value_counts()
        pos = counts.get("Positive", 0)
        neu = counts.get("Neutral", 0)
        neg = counts.get("Negative", 0)

        c1, c2, c3 = st.columns(3)
        c1.metric("😊 Positive", pos)
        c2.metric("😐 Neutral", neu)
        c3.metric("😡 Negative", neg)

        st.subheader("Sentiment Distribution")
        fig, ax = plt.subplots()
        ax.bar(["Positive", "Neutral", "Negative"], [pos, neu, neg])
        st.pyplot(fig)

        st.subheader("📊 Sentiment Percentage")

        total = pos + neu + neg
        if total > 0:
            sizes = [(pos/total)*100, (neu/total)*100, (neg/total)*100]
            labels = [
                f"Positive ({sizes[0]:.1f}%)",
                f"Neutral ({sizes[1]:.1f}%)",
                f"Negative ({sizes[2]:.1f}%)"
            ]
            fig2, ax2 = plt.subplots()
            ax2.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
            ax2.axis("equal")
            st.pyplot(fig2)

        st.subheader("📊 Overall Product Performance")
        suggestion, color = product_suggestion(pos, neu, neg)

        st.markdown(f"""
        <div style="border-left: 8px solid {color};
        padding: 16px;
        background: rgba(255,255,255,0.08);
        border-radius: 8px;
        font-size: 18px;">
        {suggestion}
        </div>
        """, unsafe_allow_html=True)

        st.subheader("Sample Reviews")
        st.dataframe(product_df[["review", "predicted_sentiment"]].head(20),
                     use_container_width=True)

else:
    st.info("Upload a CSV dataset to continue.")



