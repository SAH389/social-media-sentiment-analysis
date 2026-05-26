import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

positive_tweets = [
    "I absolutely love this product! Best purchase ever!",
    "Amazing experience today, feeling so happy and grateful!",
    "Just had the best coffee of my life, highly recommend!",
    "Great customer service, they really went above and beyond!",
    "This movie was fantastic, totally worth watching!",
    "So excited about the new update, it's so much better now!",
    "Wonderful day with family, feeling blessed!",
    "The new feature is brilliant, saves me so much time!",
    "Incredible performance, absolutely loved every moment!",
    "Best decision I ever made, so happy with the results!",
    "This app is a game changer, highly recommend to everyone!",
    "Feeling motivated and ready to crush my goals today!",
    "Just got promoted! Hard work really does pay off!",
    "The food here is absolutely delicious, will come back!",
    "Thrilled with my new phone, the camera quality is stunning!",
    "Such a heartwarming story, made my whole day better!",
    "Outstanding quality, exceeded all my expectations!",
    "Love the new design, very clean and user friendly!",
    "Super impressed with the delivery speed, great service!",
    "This tutorial was incredibly helpful, learned so much!",
]

negative_tweets = [
    "Terrible experience, will never use this service again!",
    "Worst product I have ever bought, complete waste of money.",
    "So frustrated with the constant bugs and crashes!",
    "Disappointed with the quality, expected so much better.",
    "Customer support was rude and completely unhelpful.",
    "This update ruined everything, please revert the changes!",
    "Horrible experience, waited 2 hours and got no response.",
    "The food was cold and tasteless, very disappointing.",
    "Lost all my data because of their poor software quality.",
    "Absolutely disgusted with how they handled this situation.",
    "Cannot believe how bad this product has gotten recently.",
    "Wasted my entire day dealing with their useless service.",
    "The app keeps crashing every time I try to use it.",
    "Never again! This company has completely lost my trust.",
    "Extremely overpriced for such poor quality and service.",
    "Terrible packaging, product arrived completely damaged.",
    "Very unhappy with the misleading advertisement.",
    "Poor performance and constant errors, very unreliable.",
    "This is the worst experience I have had in a long time.",
    "Regret buying this, total disappointment all around.",
]

neutral_tweets = [
    "Just got the new update installed on my device.",
    "Went to the store today to pick up a few things.",
    "The meeting has been rescheduled to next Monday.",
    "Weather seems okay today, a bit cloudy outside.",
    "Finished reading the report and submitted it on time.",
    "The package arrived this afternoon as expected.",
    "Tried the new restaurant that opened down the street.",
    "Currently working on a new project at the office.",
    "The event starts at 7pm at the community center.",
    "Just updated my profile picture on social media.",
    "Attended a webinar on data analytics this morning.",
    "The quarterly results have been published online.",
    "Switched to a new browser to try something different.",
    "The library closes at 8pm on weekdays.",
    "Running a bit late for the morning stand-up call.",
    "The conference will be held virtually this year.",
    "Downloaded the latest version of the software today.",
    "The team is working on finalizing the project scope.",
    "Received an email about the upcoming system maintenance.",
    "The new policy will take effect from next quarter.",
]

platforms = ["Twitter", "Instagram", "Facebook", "LinkedIn", "Reddit"]
topics = ["Technology", "Food", "Sports", "Entertainment", "Education", "Business", "Health"]
locations = ["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune", "Kolkata"]

rows = []
start_date = datetime(2024, 1, 1)

for i in range(500):
    sentiment = random.choices(["Positive", "Negative", "Neutral"], weights=[0.45, 0.30, 0.25])[0]
    if sentiment == "Positive":
        text = random.choice(positive_tweets)
        score = round(random.uniform(0.3, 1.0), 2)
    elif sentiment == "Negative":
        text = random.choice(negative_tweets)
        score = round(random.uniform(-1.0, -0.3), 2)
    else:
        text = random.choice(neutral_tweets)
        score = round(random.uniform(-0.2, 0.2), 2)

    date = start_date + timedelta(days=random.randint(0, 365))
    rows.append({
        "id": i + 1,
        "date": date.strftime("%Y-%m-%d"),
        "platform": random.choice(platforms),
        "topic": random.choice(topics),
        "location": random.choice(locations),
        "text": text,
        "sentiment": sentiment,
        "sentiment_score": score,
        "likes": random.randint(0, 5000),
        "retweets": random.randint(0, 1000),
        "followers": random.randint(100, 100000),
    })

df = pd.DataFrame(rows)
df.to_csv("/home/claude/sentiment_project/data/social_media_sentiment.csv", index=False)
print(f"Dataset created: {len(df)} rows")
print(df.head())
print(df["sentiment"].value_counts())
