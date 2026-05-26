# 📊 Social Media Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

> Analyzing public sentiment on social media posts using **Natural Language Processing (NLP)** and **Machine Learning** — with a live interactive dashboard.

---

## 🔍 Project Overview

This project performs end-to-end sentiment analysis on social media data to classify posts as **Positive**, **Negative**, or **Neutral**. It includes full exploratory data analysis, machine learning classification, and an interactive Streamlit dashboard with a live sentiment predictor.

---

## 🎯 Objectives

- Perform **Exploratory Data Analysis (EDA)** on 500 social media posts
- Visualize sentiment trends across **platforms, topics, and time**
- Build a **TF-IDF + Logistic Regression** classification model
- Evaluate using **accuracy, precision, recall, F1-score, and confusion matrix**
- Deploy an **interactive dashboard** with real-time sentiment prediction

---

## 📁 Project Structure

```
social-media-sentiment-analysis/
│
├── data/
│   ├── social_media_sentiment.csv      # Main dataset (500 posts)
│   └── generate_data.py                # Script to regenerate dataset
│
├── notebooks/
│   └── Sentiment_Analysis.ipynb        # Full Jupyter Notebook with EDA + ML
│
├── dashboard/
│   └── app.py                          # Streamlit interactive dashboard
│
├── charts/
│   ├── 1_sentiment_distribution.png
│   ├── 2_sentiment_by_platform.png
│   ├── 3_monthly_trend.png
│   ├── 4_score_distribution.png
│   ├── 5_wordclouds.png
│   ├── 6_sentiment_by_topic.png
│   ├── 7_engagement_analysis.png
│   └── 8_confusion_matrix.png
│
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Description

| Column | Description |
|---|---|
| `id` | Unique post identifier |
| `date` | Date of the post (2024) |
| `platform` | Social media platform (Twitter, Instagram, etc.) |
| `topic` | Post topic (Technology, Food, Sports, etc.) |
| `location` | City of the user |
| `text` | Post content |
| `sentiment` | Label: Positive / Negative / Neutral |
| `sentiment_score` | Score from -1.0 (very negative) to +1.0 (very positive) |
| `likes` | Number of likes |
| `retweets` | Number of retweets/shares |
| `followers` | Follower count of the user |

---

## 📈 Key Visualizations

- ✅ Sentiment distribution (bar + pie chart)
- ✅ Sentiment by platform
- ✅ Monthly sentiment trend (line chart)
- ✅ Sentiment score distribution (histogram)
- ✅ Word clouds (Positive / Negative / Neutral)
- ✅ Sentiment by topic
- ✅ Engagement analysis (likes & retweets)
- ✅ Confusion matrix heatmap

---

## 🤖 Machine Learning Model

| Component | Details |
|---|---|
| **Vectorizer** | TF-IDF (max 500 features, English stop words removed) |
| **Model** | Logistic Regression |
| **Train/Test Split** | 80% / 20% |
| **Evaluation** | Accuracy, Precision, Recall, F1-score |

---

## 🚀 How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/social-media-sentiment-analysis.git
cd social-media-sentiment-analysis
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Jupyter Notebook
```bash
jupyter notebook notebooks/Sentiment_Analysis.ipynb
```

### 4. Launch the Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```

---

## 🖥️ Dashboard Features

- 🔍 **Filter** by Platform, Topic, and Sentiment
- 📊 **KPI Cards** — Total posts, Positive, Negative, Neutral counts, Model Accuracy
- 📈 **Interactive Charts** — Distribution, Trends, Platform, Topic, Engagement
- ☁️ **Word Clouds** for each sentiment category
- 🤖 **Live Predictor** — Type any text and get instant sentiment prediction with confidence scores
- 📋 **Raw Data View** — Browse filtered dataset

---

## 💡 Key Insights

- **Positive posts** are the most frequent (~47% of all posts)
- **Technology and Food** topics generate the highest positive engagement
- Positive posts receive **higher average likes** compared to negative ones
- Sentiment trends show **monthly patterns** that can indicate seasonal or event-driven changes
- The model achieves **high accuracy** in classifying unseen social media posts

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| Pandas & NumPy | Data manipulation and analysis |
| Matplotlib & Seaborn | Data visualization |
| WordCloud | Word frequency visualization |
| Scikit-learn | Machine learning (TF-IDF, Logistic Regression) |
| Streamlit | Interactive web dashboard |
| Jupyter Notebook | EDA and documentation |

---

## 👩‍💻 Author

**Sahana A C**  
B.E. Computer Science & Engineering | HKBK College of Engineering, Bangalore  
📧 acsahanagowda@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/sahana-a-c-0b1a22281) | [GitHub](https://github.com/SAH389)

---

## 📄 License

This project is licensed under the MIT License.
