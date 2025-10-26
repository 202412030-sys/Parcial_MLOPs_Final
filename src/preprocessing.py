import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data(path: str):
    try:
        df = pd.read_csv(path)
        train, test = train_test_split(df, test_size=0.2, random_state=42)
        train.to_csv('data/processed/train.csv', index=False)
        test.to_csv('data/processed/test.csv', index=False)
        print(f"Data loaded from {path}. Train and test data saved to 'data/processed/'.")
    except Exception as e:
        print(f"Error loading data: {e}")

# Llamada a la función para procesar los datos
load_and_split_data('data/raw/dataset.csv')