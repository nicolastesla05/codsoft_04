import pandas as pd
import os

def load_and_preprocess(filepath: str, output_path: str):
    """
    Loads raw CSV, selects needed columns, cleans, and saves to processed folder.
    """
    # Read the data, ignoring the unnamed empty columns
    # Dealing with encoding issues if present (e.g. latin-1 common for SMS datasets)
    try:
        df = pd.read_csv(filepath, encoding='latin-1', usecols=[0, 1])
    except Exception as e:
        df = pd.read_csv(filepath, encoding='utf-8', usecols=[0, 1])

    # Rename columns for clarity
    df.columns = ['label', 'message']

    # Map labels: 'ham' -> 0, 'spam' -> 1
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    # Drop NaNs or empty messages
    df.dropna(inplace=True)

    # Save processed dataframe
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")

if __name__ == "__main__":
    raw_path = os.path.join("data", "raw", "spam.csv")
    processed_path = os.path.join("data", "processed", "processed_spam.csv")
    load_and_preprocess(raw_path, processed_path)