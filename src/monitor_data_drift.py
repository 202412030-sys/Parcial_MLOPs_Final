import pandas as pd
from evidently.report import Report
from evidently.tasks import DataDriftTask


def monitor_drift():
    try:
        # ===============================
        # 1️⃣ Cargar los datasets
        # ===============================
        reference = pd.read_csv("data/processed/train.csv")
        current = pd.read_csv("data/processed/test.csv")

        print(f"📊 Filas de referencia: {reference.shape[0]}, actuales: {current.shape[0]}")

        # ===============================
        # 2️⃣ Crear el reporte Evidently
        # ===============================
        # DataDriftTask detecta el drift general entre train y test
        task = DataDriftTask()
        report = Report(tasks=[task])

        # ===============================
        # 3️⃣ Ejecutar el análisis
        # ===============================
        report.run(reference_data=reference, current_data=current)

        # ===============================
        # 4️⃣ Guardar el reporte como HTML
        # ===============================
        report.save_html("data_drift_report.html")

        print("✅ Reporte 'data_drift_report.html' generado correctamente.")

    except Exception as e:
        print(f"⚠️ Error durante la generación del reporte: {e}")


if __name__ == "__main__":
    monitor_drift()