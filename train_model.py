
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Sample email dataset
data = {
    "message": [
        "Win a free mobile phone now",
        "Congratulations you won a lottery",
        "Claim your free prize today",
        "Get a free gift card",
        "Urgent! You have won cash",
        "Click here to claim your reward",
        "Limited offer buy now",
        "You have been selected for a prize",
        "Free entry in a contest",
        "Win money by clicking this link",
        "Hello, how are you?",
        "Please call me when you are free",
        "Meeting is scheduled for tomorrow",
        "Can you send me the project file?",
        "Your appointment is confirmed",
        "Please check your email",
        "I will reach home soon",
        "Let's meet for lunch",
        "Thank you for your help",
        "The class starts at 10 AM"
    ],
    "label": [
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "ham", "ham", "ham", "ham", "ham",
        "ham", "ham", "ham", "ham", "ham"
    ]
}

df = pd.DataFrame(data)

X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Email Spam Detection Model Trained!")
print("Test Accuracy:", round(accuracy * 100, 2), "%")

joblib.dump(model, "spam_model.pkl")
print("Model saved successfully!")
