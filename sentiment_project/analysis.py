import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from wordcloud import WordCloud
import warnings
warnings.filterwarnings("ignore")

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 120})
COLORS = {"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#3498db"}
PALETTE = list(COLORS.values())

df = pd.read_csv("/home/claude/sentiment_project/data/social_media_sentiment.csv")
df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.strftime("%b")
df["month_num"] = df["date"].dt.month

# ── 1. Sentiment Distribution ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Sentiment Distribution", fontsize=15, fontweight="bold", y=1.01)

counts = df["sentiment"].value_counts()
axes[0].bar(counts.index, counts.values,
            color=[COLORS[s] for s in counts.index], edgecolor="white", linewidth=1.2)
axes[0].set_title("Count by Sentiment")
axes[0].set_ylabel("Number of Posts")
for i, (s, v) in enumerate(zip(counts.index, counts.values)):
    axes[0].text(i, v + 3, str(v), ha="center", fontweight="bold")

axes[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
            colors=[COLORS[s] for s in counts.index],
            startangle=140, wedgeprops=dict(edgecolor="white", linewidth=2))
axes[1].set_title("Sentiment Share")
plt.tight_layout()
plt.savefig("/home/claude/sentiment_project/charts/1_sentiment_distribution.png", bbox_inches="tight")
plt.close()
print("Chart 1 done")

# ── 2. Sentiment by Platform ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5))
platform_sentiment = df.groupby(["platform", "sentiment"]).size().unstack(fill_value=0)
platform_sentiment[["Positive", "Negative", "Neutral"]].plot(
    kind="bar", ax=ax, color=PALETTE, edgecolor="white", linewidth=1)
ax.set_title("Sentiment Distribution by Platform", fontsize=14, fontweight="bold")
ax.set_xlabel("Platform"); ax.set_ylabel("Number of Posts")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title="Sentiment")
plt.tight_layout()
plt.savefig("/home/claude/sentiment_project/charts/2_sentiment_by_platform.png", bbox_inches="tight")
plt.close()
print("Chart 2 done")

# ── 3. Monthly Sentiment Trend ─────────────────────────────────────────────────
month_order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
monthly = (df.groupby(["month_num","month","sentiment"])
             .size().reset_index(name="count"))
monthly = monthly.sort_values("month_num")

fig, ax = plt.subplots(figsize=(13, 5))
for sentiment, color in COLORS.items():
    sub = monthly[monthly["sentiment"] == sentiment]
    ax.plot(sub["month"], sub["count"], marker="o", label=sentiment,
            color=color, linewidth=2.2, markersize=6)
ax.set_title("Monthly Sentiment Trend (2024)", fontsize=14, fontweight="bold")
ax.set_xlabel("Month"); ax.set_ylabel("Number of Posts")
ax.legend(title="Sentiment"); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/sentiment_project/charts/3_monthly_trend.png", bbox_inches="tight")
plt.close()
print("Chart 3 done")

# ── 4. Sentiment Score Distribution ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
for sentiment, color in COLORS.items():
    sub = df[df["sentiment"] == sentiment]["sentiment_score"]
    ax.hist(sub, bins=20, alpha=0.7, color=color, label=sentiment, edgecolor="white")
ax.set_title("Sentiment Score Distribution", fontsize=14, fontweight="bold")
ax.set_xlabel("Sentiment Score (-1 = Very Negative, +1 = Very Positive)")
ax.set_ylabel("Frequency"); ax.legend(title="Sentiment"); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/sentiment_project/charts/4_score_distribution.png", bbox_inches="tight")
plt.close()
print("Chart 4 done")

# ── 5. Word Clouds ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Word Clouds by Sentiment", fontsize=14, fontweight="bold")
for ax, sentiment in zip(axes, ["Positive", "Negative", "Neutral"]):
    text = " ".join(df[df["sentiment"] == sentiment]["text"].tolist())
    wc = WordCloud(width=400, height=250, background_color="white",
                   colormap="Greens" if sentiment=="Positive" else
                             "Reds" if sentiment=="Negative" else "Blues",
                   max_words=60).generate(text)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off"); ax.set_title(sentiment, fontweight="bold", color=COLORS[sentiment])
plt.tight_layout()
plt.savefig("/home/claude/sentiment_project/charts/5_wordclouds.png", bbox_inches="tight")
plt.close()
print("Chart 5 done")

# ── 6. Sentiment by Topic ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
topic_sentiment = df.groupby(["topic", "sentiment"]).size().unstack(fill_value=0)
topic_sentiment[["Positive", "Negative", "Neutral"]].plot(
    kind="bar", ax=ax, color=PALETTE, edgecolor="white", linewidth=1)
ax.set_title("Sentiment by Topic", fontsize=14, fontweight="bold")
ax.set_xlabel("Topic"); ax.set_ylabel("Number of Posts")
ax.set_xticklabels(ax.get_xticklabels(), rotation=15)
ax.legend(title="Sentiment")
plt.tight_layout()
plt.savefig("/home/claude/sentiment_project/charts/6_sentiment_by_topic.png", bbox_inches="tight")
plt.close()
print("Chart 6 done")

# ── 7. Engagement Analysis ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Engagement by Sentiment", fontsize=14, fontweight="bold")

for sentiment in ["Positive", "Negative", "Neutral"]:
    sub = df[df["sentiment"] == sentiment]
    axes[0].boxplot(sub["likes"], positions=[["Positive","Negative","Neutral"].index(sentiment)],
                    patch_artist=True,
                    boxprops=dict(facecolor=COLORS[sentiment], alpha=0.7))
axes[0].set_xticks([0,1,2]); axes[0].set_xticklabels(["Positive","Negative","Neutral"])
axes[0].set_title("Likes Distribution"); axes[0].set_ylabel("Likes")

avg_eng = df.groupby("sentiment")[["likes","retweets"]].mean()
avg_eng.plot(kind="bar", ax=axes[1], color=["#f39c12","#9b59b6"], edgecolor="white")
axes[1].set_title("Avg Likes & Retweets"); axes[1].set_ylabel("Average Count")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig("/home/claude/sentiment_project/charts/7_engagement_analysis.png", bbox_inches="tight")
plt.close()
print("Chart 7 done")

# ── 8. ML Model ───────────────────────────────────────────────────────────────
print("\n── Machine Learning Model ──")
X = df["text"]; y = df["sentiment"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

tfidf = TfidfVectorizer(max_features=500, stop_words="english")
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.2%}")
print(classification_report(y_test, y_pred))

# Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 5))
cm = confusion_matrix(y_test, y_pred, labels=["Positive","Negative","Neutral"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Positive","Negative","Neutral"],
            yticklabels=["Positive","Negative","Neutral"], ax=ax)
ax.set_title(f"Confusion Matrix  |  Accuracy: {acc:.2%}", fontsize=13, fontweight="bold")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("/home/claude/sentiment_project/charts/8_confusion_matrix.png", bbox_inches="tight")
plt.close()
print("Chart 8 done")

print("\nAll charts saved successfully!")
