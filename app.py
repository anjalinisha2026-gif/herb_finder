import os
import pandas as pd
import streamlit as st
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Medicinal Plant and Herb Finder", page_icon="🌿", layout="centered")

st.markdown("""
<style>
.hero {background: linear-gradient(135deg,#1b5e20,#43a047); padding: 22px 18px; border-radius: 16px; color: white; text-align: center; margin-bottom: 14px;}
.hero h1 {color: white; font-size: 1.6rem; margin: 0;}
.hero p {margin: 6px 0 0 0; font-size: 0.95rem;}
.card {background: #f4faf4; border: 1px solid #c8e6c9; border-left: 6px solid #2e7d32; border-radius: 12px; padding: 16px; margin: 12px 0; color: #1b2b1b;}
.card h2 {margin: 0; color: #1b5e20; font-size: 1.4rem;}
.sci {font-style: italic; color: #4a6b4a; margin-bottom: 8px;}
.label {font-weight: 700; color: #2e7d32; margin-top: 10px; margin-bottom: 2px;}
.chip {display: inline-block; background: #c8e6c9; color: #1b5e20; padding: 3px 10px; border-radius: 14px; margin: 2px 4px 2px 0; font-size: 0.85rem;}
.note {background: #fff8e1; border-left: 4px solid #f9a825; padding: 8px 12px; margin-top: 12px; border-radius: 6px; font-size: 0.85rem;}
</style>
""", unsafe_allow_html=True)

BASE = os.path.dirname(os.path.abspath(__file__))
STOP_WORDS = {"the", "and", "for", "with", "what", "good", "use", "used", "plant", "herb"}


@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(BASE, "plants.csv")).fillna("")


df = load_data()


@st.cache_resource
def build_model():
    texts = (df["traditional_uses"] + " " + df["common_complaints"] + " " + df["everyday_uses"]).str.lower()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vec.fit_transform(texts)
    return vec, matrix


def search(query):
    q = query.strip().lower()
    if not q:
        return [], ""

    # Step 1: search by plant name (handles spelling mistakes)
    hits = []
    for i, row in df.iterrows():
        names = [row["name"]] + [n.strip() for n in row["other_names"].split(";") if n.strip()]
        best = 0
        for n in names:
            n = n.lower()
            score = fuzz.ratio(q, n)
            if len(q) >= 3 and q in n:
                score = max(score, 90)
            best = max(best, score)
        if best >= 75:
            hits.append((best, i))
    if hits:
        hits.sort(reverse=True)
        return [i for _, i in hits], "name"

    # Step 2: search by need, such as cold or fever (text similarity)
    vec, matrix = build_model()
    sims = cosine_similarity(vec.transform([q]), matrix).ravel()
    complaints = df["common_complaints"].str.lower()
    words = [w for w in q.replace(",", " ").split() if len(w) > 2 and w not in STOP_WORDS]
    scores = {}
    for i in range(len(df)):
        s = sims[i]
        for w in words:
            if w in complaints.iloc[i]:
                s += 0.5
        if s > 0.08:
            scores[i] = s
    ranked = sorted(scores, key=scores.get, reverse=True)[:5]
    return ranked, "need"


def show_plant(row):
    chips = "".join(
        '<span class="chip">' + c.strip().title() + "</span>"
        for c in row["common_complaints"].split(";") if c.strip()
    )
    html = (
        '<div class="card">'
        "<h2>🌿 " + row["name"] + "</h2>"
        '<div class="sci">' + row["scientific_name"] + "</div>"
        '<div class="label">Other names</div>' + row["other_names"]
        + '<div class="label">Parts used</div>' + row["parts_used"]
        + '<div class="label">Traditionally used for</div>' + chips
        + '<div class="label">Traditional usage</div>' + row["traditional_uses"]
        + '<div class="label">Everyday uses</div>' + row["everyday_uses"]
        + '<div class="label">How it is traditionally prepared</div>' + row["preparation"]
        + '<div class="label">Traditionally consumed?</div>' + row["edible"]
        + '<div class="label">Precautions</div>' + row["precautions"]
        + '<div class="note">Traditional uses are educational information, not proven medical treatments. '
        "Please consult a doctor for any health problem.</div>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def set_query(value):
    st.session_state["query"] = value


st.markdown(
    '<div class="hero"><h1>🌿 Medicinal Plant and Herb Finder</h1>'
    "<p>Type a plant name (Tulsi, Neem) or a need (cold, fever, skin)</p></div>",
    unsafe_allow_html=True,
)

st.warning(
    "Educational information only. This app does not diagnose illness or prescribe medicines. "
    "Herbs can interact with medicines, so consult a qualified doctor or Ayurvedic practitioner."
)

if "query" not in st.session_state:
    st.session_state["query"] = ""

query = st.text_input(
    "Search",
    key="query",
    placeholder="Example: tulsi, neem, cold, fever, skin...",
    label_visibility="collapsed",
)

st.caption("Quick search:")
quick = ["Cold", "Cough", "Fever", "Skin", "Digestion", "Stress"]
for start in (0, 3):
    cols = st.columns(3)
    for col, item in zip(cols, quick[start:start + 3]):
        col.button(item, on_click=set_query, args=(item,), use_container_width=True)

if query.strip():
    results, mode = search(query)
    if results:
        if mode == "name":
            st.success("Found " + str(len(results)) + " plant(s) matching the name '" + query + "'")
        else:
            st.info("Plants traditionally used for '" + query + "'")
        for i in results:
            show_plant(df.iloc[i])
    else:
        st.error("No match found. Try another plant name or a need like cold, fever or skin.")
else:
    st.subheader("Browse all plants")
    choice = st.selectbox("Choose a plant", ["-- Select a plant --"] + list(df["name"]))
    if choice != "-- Select a plant --":
        show_plant(df[df["name"] == choice].iloc[0])

st.caption("Medicinal Plant and Herb Finder | Educational Project | " + str(len(df)) + " plants in database")

