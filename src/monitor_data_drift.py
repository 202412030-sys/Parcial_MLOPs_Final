import pandas as pd
from evidently.report import Report
from evidently.metrics import DataDriftMetric


def monitor_drift():
    try:
        # ===============================
        # 1️⃣ Cargar datasets
        # ===============================
        reference = pd.read_csv("data/processed/train.csv")
        current = pd.read_csv("data/processed/test.csv")

        print(f"📊 Filas en referencia: {reference.shape[0]}, actuales: {current.shape[0]}")

        # ===============================
        # 2️⃣ Crear reporte de Evidently
        # ===============================
        report = Report(metrics=[DataDriftMetric()])

        report.run(reference_data=reference, current_data=current)

        # ===============================
        # 3️⃣ Guardar resultado
        # ===============================
        report.save("data_drift_report.html")  # método correcto en 0.7.x
        print("✅ Reporte 'data_drift_report.html' generado correctamente.")

    except Exception as e:
        print(f"⚠️ Error durante la generación del reporte: {e}")


if __name__ == "__main__":
    monitor_drift()