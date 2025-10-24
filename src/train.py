import pandas as pd
from sklearn.linear_model import LogisticRegression
import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score

def train_model():
    mlflow.set_experiment("mlops_demo")
    with mlflow.start_run():
        # Cargar los datos procesados
        data = pd.read_csv('data/processed/train.csv')
        X = data.drop('target', axis=1)
        y = data['target']
        
        # Entrenar el modelo
        model = LogisticRegression(max_iter=1000)
        model.fit(X, y)

        # Predecir para calcular métricas (por ejemplo, precisión)
        y_pred = model.predict(X)
        accuracy = accuracy_score(y, y_pred)

        # Log de las métricas y el modelo en MLflow
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Model trained with accuracy: {accuracy:.4f}. Model logged to MLflow.")

if __name__ == "__main__":
    train_model()