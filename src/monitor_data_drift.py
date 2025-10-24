import pandas as pd
from evidently.presets import DataDriftPreset  # Cambié esta línea
from evidently.core.report import Report

def monitor_drift():
    try:
        # Cargar los datos de referencia y actuales
        reference = pd.read_csv('data/processed/train.csv')
        current = pd.read_csv('data/processed/test.csv')
        
        # Generar el reporte de drift
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        
        # Guardar el reporte en formato HTML
        report.save_html('data_drift_report.html')
        
        print("Data drift report saved as HTML.")
    
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    monitor_drift()