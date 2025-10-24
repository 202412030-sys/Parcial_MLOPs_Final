import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer
import mlflow
import mlflow.sklearn
import joblib  # 👈 para guardar el modelo como .pkl
import os


def train_model():
    mlflow.set_experiment("mlops_demo")
    with mlflow.start_run():
        # ===============================
        # 1️⃣ Cargar los datos procesados
        # ===============================
        data = pd.read_csv('data/processed/train.csv')
        print(f"Dataset cargado con {data.shape[0]} filas y {data.shape[1]} columnas.")

        # ===============================
        # 2️⃣ Limpieza de columnas y target
        # ===============================
        if 'target' not in data.columns:
            raise ValueError("❌ No se encontró la columna 'target' en el dataset.")

        data['target'] = pd.to_numeric(data['target'], errors='coerce')
        data = data.dropna(subset=['target'])

        X = data.select_dtypes(include=['number']).drop(columns=['target'], errors='ignore')
        y = data['target']

        # ===============================
        # 3️⃣ Imputar valores faltantes con la mediana
        # ===============================
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='median')
        X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

        print(f"Después de la imputación: {X_imputed.isna().sum().sum()} valores faltantes.")

        if X_imputed.shape[0] == 0:
            raise ValueError("❌ No hay datos suficientes para entrenar el modelo.")

        # ===============================
        # 4️⃣ Entrenamiento del modelo
        # ===============================
        model = LogisticRegression(max_iter=1000)
        model.fit(X_imputed, y)

        # ===============================
        # 5️⃣ Evaluación
        # ===============================
        y_pred = model.predict(X_imputed)
        accuracy = accuracy_score(y, y_pred)

        # ===============================
        # 6️⃣ Registro en MLflow
        # ===============================
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, "model")

        # ===============================
        # 7️⃣ Guardar modelo local para DVC
        # ===============================
        os.makedirs("models", exist_ok=True)
        joblib.dump(model, "models/model.pkl")

        print(f"✅ Model trained successfully with accuracy: {accuracy:.4f}")
        print("📁 Modelo guardado en 'models/model.pkl' y registrado en MLflow.")


if __name__ == "__main__":
    try:
        train_model()
    except Exception as e:
        print(f"⚠️ Error durante el entrenamiento: {e}")