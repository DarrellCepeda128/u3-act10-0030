from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import SelfTrainingClassifier


def obtener_datos_sucursales() -> pd.DataFrame:
    """Construye el DataFrame del Ejercicio No. 10 de rentabilidad de sucursales."""
    datos_sucursales = {
        "Sucursal_ID": [f"SUC-{i:03d}" for i in range(1, 13)],
        "Clientes_Nuevos_Mes": [180, 210, 25, 30, 195, 220, 175, 200, 20, 35, 28, 22],
        "Costo_Operativo_Miles": [40, 42, 85, 90, 38, 45, 41, 39, 88, 92, 82, 95],
        "Etiqueta": [1, 1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1],  # 1=Rentable, 0=Déficit, -1=Sin etiquetar
    }
    return pd.DataFrame(datos_sucursales)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    ruta_csv = base_dir / "datos-0030" / "sucursales-0030.csv"
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)

    df = obtener_datos_sucursales()
    df.to_csv(ruta_csv, index=False)

    caracteristicas = ["Clientes_Nuevos_Mes", "Costo_Operativo_Miles"]
    X = df[caracteristicas]
    y = df["Etiqueta"]

    # 1. Modelo supervisado base (solo con las 4 sucursales etiquetadas)
    mascara_etiquetadas = y != -1
    modelo_supervisado = LogisticRegression(random_state=10)
    modelo_supervisado.fit(X[mascara_etiquetadas], y[mascara_etiquetadas])

    # 2. Modelo semisupervisado (aprovecha etiquetadas + sin etiquetar)
    modelo_semi = SelfTrainingClassifier(
        estimator=LogisticRegression(random_state=10),
        threshold=0.75,
        max_iter=10,
    )
    modelo_semi.fit(X, y)

    df["Pred_Supervisado"] = modelo_supervisado.predict(X)
    df["Etiqueta_Semisupervisada"] = modelo_semi.transduction_
    df["Confianza_PseudoEtiqueta"] = modelo_semi.predict_proba(X).max(axis=1).round(4)

    print("=== ARCHIVO GENERADO (0030) ===")
    print(f"Ruta CSV: {ruta_csv}\n")

    print("=== RESUMEN DE SUCURSALES (APRENDIZAJE SEMISUPERVISADO) ===")
    print(df.to_string(index=False))

    print("\n=== ESTADÍSTICAS DEL ENTRENAMIENTO SEMISUPERVISADO ===")
    print(f"Total sucursales: {len(df)}")
    print(f"Etiquetadas iniciales: {mascara_etiquetadas.sum()} | Sin etiquetar iniciales: {(~mascara_etiquetadas).sum()}")
    print(f"Iteraciones de SelfTrainingClassifier: {modelo_semi.n_iter_}")
    print("Conteo final de clases (0=Déficit, 1=Rentable):")
    print(df["Etiqueta_Semisupervisada"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()