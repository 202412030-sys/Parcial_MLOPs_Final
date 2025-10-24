import pandas as pd
from evidently import Report
from evidently.metrics import DataDriftTable


def monitor_drift():
    try:
        # ===============================
        # 1️⃣ Cargar datasets
        # ===============================
        reference = pd.read_csv("data/processed/train.csv")
        current = pd.read_csv("data/processed/test.csv")

        print(f"📊 Filas de referencia: {reference.shape[0]}, actuales: {current.shape[0]}")

        # ===============================
        # 2️⃣ Crear y ejecutar el reporte Evidently
        # ===============================
        report = Report(metrics=[DataDriftTable()])
        report.run(reference_data=reference, current_data=current)

        # ===============================
        # 3️⃣ Guardar el resultado como HTML
        # ===============================
        report.save("data_drift_report.html")
        print("✅ Reporte 'data_drift_report.html' generado correctamente.")

    except Exception as e:
        print(f"⚠️ Error durante la generación del reporte: {e}")


if __name__ == "__main__":
    monitor_drift()