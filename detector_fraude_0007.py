import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

print("Alexandro Aguilar NC 0007")

os.makedirs("datos", exist_ok=True)

datos_fraude_banco = {
    "Transaccion_ID": [f"TX-{i:03d}" for i in range(1, 13)],
    "Monto_USD": [120, 150, 1800, 2100, 110, 140, 135, 160, 1950, 2200, 1750, 2050],
    "Hora_Dia": [14, 16, 3, 2, 12, 15, 11, 17, 4, 1, 3, 2],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Legítima, 1=Fraude, -1=Sin etiquetar
}

df = pd.DataFrame(datos_fraude_banco)
df.to_csv("datos/transacciones_banco.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
resumen_inicial = (
    df["Etiqueta"]
    .value_counts()
    .rename({-1: "Sin Etiquetar (-1)", 0: "Legítima (0)", 1: "Fraude (1)"})
)
print(resumen_inicial)

X = df[["Monto_USD", "Hora_Dia"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los datos etiquetados y los sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Legítima", 1: "FRAUDE DETECTADO"})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df[["Transaccion_ID", "Monto_USD", "Hora_Dia", "Etiqueta", "Estado_Final"]])
print("\nConteo por estado final:")
print(df["Estado_Final"].value_counts())

descubiertos = df[(df["Etiqueta"] == -1) & (df["Prediccion_Final"] == 1)]
print("\nFraudes descubiertos automáticamente en transacciones sin etiquetar:")
print(descubiertos[["Transaccion_ID", "Monto_USD", "Hora_Dia", "Estado_Final"]])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Estado inicial de las etiquetas
sns.scatterplot(
    data=df,
    x="Hora_Dia",
    y="Monto_USD",
    hue="Etiqueta",
    palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=120,
    ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (Sin Etiquetar en Gris)")
axes[0].set_xlabel("Hora del Día (0 - 24 hrs)")
axes[0].set_ylabel("Monto de Transacción ($ USD)")

# Gráfica 2: Resultado tras el entrenamiento semisupervisado
sns.scatterplot(
    data=df,
    x="Hora_Dia",
    y="Monto_USD",
    hue="Estado_Final",
    palette={"Legítima": "dodgerblue", "FRAUDE DETECTADO": "crimson"},
    s=120,
    ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas)")
axes[1].set_xlabel("Hora del Día (0 - 24 hrs)")
axes[1].set_ylabel("Monto de Transacción ($ USD)")

plt.tight_layout()
plt.show()
print("Alexandro Aguilar NC 0007")