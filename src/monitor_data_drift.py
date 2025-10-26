import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

def monitor_drift():
    try:
        # ===============================
        # 1️⃣ Cargar los datasets
        # ===============================
        reference = pd.read_csv("data/processed/train.csv")
        current = pd.read_csv("data/processed/test.csv")

        print(f"📊 Filas referencia: {reference.shape[0]}, actuales: {current.shape[0]}")

        # ===============================
        # 2️⃣ Crear reporte Evidently clásico
        # ===============================
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)

        # ===============================
        # 3️⃣ Guardar reporte HTML
        # ===============================
        report.save_html("data_drift_report.html")

        print("✅ Reporte 'data_drift_report.html' generado correctamente (Evidently 0.4.25).")

    except Exception as e:
        print(f"⚠️ Error generando el reporte: {e}")


if __name__ == "__main__":
    monitor_drift()