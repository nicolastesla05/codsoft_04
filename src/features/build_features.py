import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib
import os

def build_features(processed_path: str, model_dir: str):
    """
    Loads processed data, builds TF-IDF features, splits into train/test sets,
    and returns X_train, X_test, y_train, y_test along with saving the vectorizer.
    """
    df = pd.read_csv(processed_path)
    # Ensure no NaNs from empty texts
    df.dropna(subset=['message'], inplace=True)
    
    X = df['message']
    y = df['label']
    
    # Train-test split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Text vectorization using TF-IDF
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    # Save the TF-IDF vectorizer for later inference
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(tfidf, os.path.join(model_dir, 'tfidf_vectorizer.pkl'))
    print(f"TF-IDF vectorizer saved to {model_dir}")
    
    return X_train_tfidf, X_test_tfidf, y_train, y_test

if __name__ == "__main__":
    processed_path = os.path.join("data", "processed", "processed_spam.csv")
    model_dir = "models"
    build_features(processed_path, model_dir)