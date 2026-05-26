import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from wordcloud import WordCloud
import warnings
warnings.filterwarnings("ignore")

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

COLORS = {"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#3498db"}

# ── Load Data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("data/social_media_sentiment.csv")
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.strftime("%b")
    df["month_num"] = df["date"].dt.month
    return df

@st.cache_resource
def train_model(df):
    X, y = df["text"], df["sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    tfidf = TfidfVectorizer(max_features=500, stop_words="english")
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec  = tfidf.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_vec))
    return model, tfidf, acc

df = load_data()
model, tfidf, acc = train_model(df)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📊 Social Media Sentiment Analysis Dashboard")
st.markdown("**Analyzing public sentiment across platforms using NLP & Machine Learning**")
st.markdown("---")

# ── Sidebar Filters ────────────────────────────────────────────────────────────
st.sidebar.header("🔍 Filters")
platforms  = st.sidebar.multiselect("Platform",  df["platform"].unique(),  default=list(df["platform"].unique()))
topics     = st.sidebar.multiselect("Topic",     df["topic"].unique(),     default=list(df["topic"].unique()))
sentiments = st.sidebar.multiselect("Sentiment", df["sentiment"].unique(), default=list(df["sentiment"].unique()))

filtered = df[
    df["platform"].isin(platforms) &
    df["topic"].isin(topics) &
    df["sentiment"].isin(sentiments)
]

# ── KPI Cards ──────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("📝 Total Posts",    len(filtered))
k2.metric("😊 Positive",       len(filtered[filtered["sentiment"]=="Positive"]))
k3.metric("😠 Negative",       len(filtered[filtered["sentiment"]=="Negative"]))
k4.metric("😐 Neutral",        len(filtered[filtered["sentiment"]=="Neutral"]))
k5.metric("🤖 Model Accuracy", f"{acc:.0%}")

st.markdown("---")

# ── Row 1: Distribution + Platform ────────────────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    st.subheader("Sentiment Distribution")
    counts = filtered["sentiment"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    axes[0].bar(counts.index, counts.values,
                color=[COLORS[s] for s in counts.index], edgecolor="white")
    for i,(s,v) in enumerate(zip(counts.index, counts.values)):
        axes[0].text(i, v+1, str(v), ha="center", fontweight="bold", fontsize=9)
    axes[0].set_ylabel("Count"); axes[0].set_title("By Count")
    axes[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
                colors=[COLORS[s] for s in counts.index],
                startangle=140, wedgeprops=dict(edgecolor="white", linewidth=1.5))
    axes[1].set_title("Share (%)")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

with c2:
    st.subheader("Sentiment by Platform")
    ps = filtered.groupby(["platform","sentiment"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ps[["Positive","Negative","Neutral"]].plot(kind="bar", ax=ax,
        color=["#2ecc71","#e74c3c","#3498db"], edgecolor="white")
    ax.set_xlabel(""); ax.set_ylabel("Posts")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ── Row 2: Trend + Topic ──────────────────────────────────────────────────────
c3, c4 = st.columns(2)

with c3:
    st.subheader("Monthly Sentiment Trend")
    monthly = filtered.groupby(["month_num","month","sentiment"]).size().reset_index(name="count")
    monthly = monthly.sort_values("month_num")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for sentiment, color in COLORS.items():
        sub = monthly[monthly["sentiment"]==sentiment]
        ax.plot(sub["month"], sub["count"], marker="o", label=sentiment,
                color=color, linewidth=2, markersize=5)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    ax.set_xlabel("Month"); ax.set_ylabel("Posts")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

with c4:
    st.subheader("Sentiment by Topic")
    ts = filtered.groupby(["topic","sentiment"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ts[["Positive","Negative","Neutral"]].plot(kind="bar", ax=ax,
        color=["#2ecc71","#e74c3c","#3498db"], edgecolor="white")
    ax.set_xlabel(""); ax.set_ylabel("Posts")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, fontsize=8)
    ax.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ── Row 3: Word Clouds ────────────────────────────────────────────────────────
st.subheader("☁️ Word Clouds by Sentiment")
wc1, wc2, wc3 = st.columns(3)
for col, sentiment, cmap in zip([wc1,wc2,wc3],
                                 ["Positive","Negative","Neutral"],
                                 ["Greens","Reds","Blues"]):
    text = " ".join(filtered[filtered["sentiment"]==sentiment]["text"].tolist())
    if text.strip():
        wc = WordCloud(width=400, height=220, background_color="white",
                       colormap=cmap, max_words=50).generate(text)
        fig, ax = plt.subplots(figsize=(5,3))
        ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
        ax.set_title(sentiment, fontweight="bold", color=COLORS[sentiment])
        col.pyplot(fig); plt.close()
    else:
        col.info(f"No {sentiment} posts in selection.")

# ── Row 4: Engagement ─────────────────────────────────────────────────────────
st.subheader("❤️ Engagement Analysis")
e1, e2 = st.columns(2)

with e1:
    avg_eng = filtered.groupby("sentiment")[["likes","retweets"]].mean().round(0)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    avg_eng.plot(kind="bar", ax=ax, color=["#f39c12","#9b59b6"], edgecolor="white")
    ax.set_title("Avg Likes & Retweets by Sentiment")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_ylabel("Average"); ax.legend(fontsize=9)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

with e2:
    st.subheader("Score Distribution")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for sentiment, color in COLORS.items():
        sub = filtered[filtered["sentiment"]==sentiment]["sentiment_score"]
        if len(sub): ax.hist(sub, bins=15, alpha=0.65, color=color, label=sentiment, edgecolor="white")
    ax.set_xlabel("Sentiment Score"); ax.set_ylabel("Frequency")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ── Live Predictor ────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🤖 Live Sentiment Predictor")
st.markdown("Type any social media post below and the model will predict its sentiment.")

user_input = st.text_area("Enter post text:", placeholder="e.g. This product is absolutely amazing!")
if st.button("Predict Sentiment", type="primary") and user_input.strip():
    vec = tfidf.transform([user_input])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    classes = model.classes_

    emoji = {"Positive":"😊","Negative":"😠","Neutral":"😐"}
    color_map = {"Positive":"green","Negative":"red","Neutral":"blue"}

    st.markdown(f"### Prediction: {emoji[pred]} **:{color_map[pred]}[{pred}]**")
    prob_df = pd.DataFrame({"Sentiment": classes, "Confidence": proba}).sort_values("Confidence", ascending=False)
    for _, row in prob_df.iterrows():
        st.progress(float(row["Confidence"]), text=f"{row['Sentiment']}: {row['Confidence']:.1%}")

# ── Raw Data ──────────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📋 View Raw Data"):
    st.dataframe(filtered[["date","platform","topic","sentiment","sentiment_score","likes","retweets","text"]]
                 .sort_values("date", ascending=False).reset_index(drop=True), use_container_width=True)

st.markdown("---")
st.markdown("**Built by Sahana A C** · Social Media Sentiment Analysis · Python | NLP | Scikit-learn | Streamlit")
