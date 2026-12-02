# Proyecto 1 · Variante A — Pareja 3: evaluación en test, matrices de confusión y tiempos
#
# Esta parte hace tres cosas:
# 1. Lee la mejor BASE (KNN con 64 características) y la mejor PROPUESTA (PCA + KNN) que ya
#    eligieron la Pareja 1 y la Pareja 2 usando solo validación cruzada
# 2. Las reentrena con el 100 % del desarrollo (1437 muestras) y las evalúa una sola vez en
#    la prueba reservada (360 muestras)
# 3. Genera matrices de confusión (cmap='magma') y mide tiempos de predicción
#
# La prueba no se usa para elegir nada; no se reporta DE en test; análisis descriptivo

# %% Imports y versiones
from pathlib import Path
import json
import time
import platform
import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# Registro de versiones
print("Python:", platform.python_version())
print("scikit-learn:", sklearn.__version__)
print("numpy:", np.__version__)
print("pandas:", pd.__version__)
print("matplotlib:", matplotlib.__version__)
print("seaborn:", sns.__version__)

# %% Rutas del proyecto
# Buscamos la carpeta raíz subiendo desde donde estemos
def buscar_raiz():
    # Probamos primero con la carpeta actual y sus padres
    candidatos = [Path.cwd()] + list(Path.cwd().parents)
    for carpeta in candidatos:
        if (carpeta / "readme.md").is_file() and (carpeta / "results" / "pareja_1").is_dir():
            return carpeta
    # Si no, probamos con la carpeta donde vive este archivo
    try:
        aqui = Path(__file__).resolve().parent
        for carpeta in [aqui] + list(aqui.parents):
            if (carpeta / "readme.md").is_file() and (carpeta / "results" / "pareja_1").is_dir():
                return carpeta
    except NameError:
        pass  # En un notebook no existe __file__
    raise FileNotFoundError("Ejecuta desde dentro de la carpeta del proyecto (p_03).")


RAIZ = buscar_raiz()
DIR_P1 = RAIZ / "results" / "pareja_1"
DIR_P2 = RAIZ / "results" / "pareja_2"
DIR_P3 = RAIZ / "results" / "pareja_3"
DIR_PLOTS = RAIZ / "report" / "plots"
DIR_P3.mkdir(parents=True, exist_ok=True)
DIR_PLOTS.mkdir(parents=True, exist_ok=True)

# Parámetros fijados por el protocolo (no se tocan mirando test)
N_MEDICIONES = 5          # mediciones de tiempo por modelo (después de 1 calentamiento)
MAX_PIXEL = 16.0          # escala conocida de load_digits: [0, 16]

# Estilo claro
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "axes.titleweight": "bold"})

print("Raíz del proyecto:", RAIZ)

# %% [markdown]
# ## 1. Leer los modelos ya elegidos (sin mirar test)

# %% Cargar selecciones y la partición guardada
def leer_json(ruta):
    # Lee un archivo json y avisa claro si falta
    try:
        with open(ruta, "r", encoding="utf-8") as archivo:
            return json.load(archivo)
    except FileNotFoundError:
        raise FileNotFoundError("Falta el archivo: " + str(ruta))


sel_base = leer_json(DIR_P1 / "selected_base.json")
sel_prop = leer_json(DIR_P2 / "selected_proposal.json")
indices = leer_json(DIR_P1 / "indices.json")

# Semillas que dejó guardadas la Pareja 1 (una para el split y una por cada repetición del CV)
SEMILLA_SPLIT = int(indices["protocol"]["split_random_state"])
SEMILLAS_CV = [int(r["random_state"]) for r in indices["protocol"]["repetition_seed_records"]]

# Checamos que ninguna de las dos selecciones haya usado test
if sel_base["test_used_for_selection"] or sel_prop["test_used_for_selection"]:
    raise ValueError("Una selección usó test: no se puede continuar.")

K_BASE = int(sel_base["selected_k"])
K_PROP = int(sel_prop["selected_k"])
VARIANZA_PROP = float(sel_prop["selected_variance_target"])

print("Mejor BASE     -> KNN k =", K_BASE, "con 64 características")
print("Mejor PROPUESTA-> PCA", VARIANZA_PROP, "+ KNN k =", K_PROP)
print("Semillas -> split:", SEMILLA_SPLIT, "| CV por repetición:", SEMILLAS_CV)

# %% Reconstruir X, y y el split guardado
digits = load_digits()
X = digits.data / MAX_PIXEL      # misma normalización fija que la Pareja 1
y = digits.target

pos_dev = np.array(indices["development_sample_indices"])
pos_test = np.array(indices["test_sample_indices"])

# Verificaciones de sanidad
if len(set(pos_dev) & set(pos_test)) != 0:
    raise ValueError("Desarrollo y prueba se traslapan.")
if len(pos_dev) + len(pos_test) != X.shape[0]:
    raise ValueError("Los índices no cubren todo el dataset.")

X_dev, y_dev = X[pos_dev], y[pos_dev]
X_test, y_test = X[pos_test], y[pos_test]

# checamos que sean 1437 y 360 y cuántas imágenes de cada dígito quedaron en cada parte
print("X_dev:", X_dev.shape, "| X_test:", X_test.shape)
if X_dev.shape[0] != 1437 or X_test.shape[0] != 360:
    raise ValueError("Se esperaban 1,437 / 360 muestras.")

conteos = pd.DataFrame({
    "clase": list(range(10)),
    "desarrollo": np.bincount(y_dev, minlength=10),
    "prueba": np.bincount(y_test, minlength=10),
})
print(conteos.to_string(index=False))
conteos.to_csv(DIR_P3 / "conteos_por_clase_split.csv", index=False)

# %% [markdown]
# ## 2. Reentrenar con el 100 % del desarrollo y evaluar en test una sola vez

# %% Funciones para construir los modelos
def crear_modelo_base(k):
    # Base: solo KNN sobre las 64 características
    return Pipeline([
        ("knn", KNeighborsClassifier(n_neighbors=k, metric="minkowski", p=2,
                                     weights="uniform", algorithm="brute")),
    ])


def crear_modelo_propuesta(varianza, k):
    # Propuesta: PCA (sin whitening) + el mismo KNN
    # svd_solver='full' para que n_components=float funcione igual que en la Pareja 2
    return Pipeline([
        ("pca", PCA(n_components=varianza, whiten=False, svd_solver="full")),
        ("knn", KNeighborsClassifier(n_neighbors=k, metric="minkowski", p=2,
                                     weights="uniform", algorithm="brute")),
    ])


modelos = {
    "Base (KNN, 64 car.)": crear_modelo_base(K_BASE),
    "Propuesta (PCA + KNN)": crear_modelo_propuesta(VARIANZA_PROP, K_PROP),
}

# %% Entrenamiento final (solo con desarrollo)
for nombre, modelo in modelos.items():
    modelo.fit(X_dev, y_dev)   # PCA y KNN se ajustan solo con desarrollo

dim_base = 64
dim_prop = int(modelos["Propuesta (PCA + KNN)"].named_steps["pca"].n_components_)
dims = {"Base (KNN, 64 car.)": dim_base, "Propuesta (PCA + KNN)": dim_prop}
print("Dimensión final base:", dim_base, "| dimensión final propuesta:", dim_prop)

# %% Evaluación única en test (un solo predict para las métricas)
predicciones = {}   # guardamos las predicciones para las matrices y el CSV
filas_metricas = []

for nombre, modelo in modelos.items():
    y_pred = modelo.predict(X_test)      # <- la única predicción "de evaluación" en test
    predicciones[nombre] = y_pred
    fila = {
        "modelo": nombre,
        "k": K_BASE if nombre.startswith("Base") else K_PROP,
        "dimension": dims[nombre],
        "f1_macro_test": f1_score(y_test, y_pred, average="macro"),
        "exactitud_test": accuracy_score(y_test, y_pred),
        "errores_test": int((y_pred != y_test).sum()),
    }
    filas_metricas.append(fila)

tabla_test = pd.DataFrame(filas_metricas)
# Diferencia propuesta - base (un solo número, sin DE porque es una sola evaluación)
dif_f1 = tabla_test.loc[1, "f1_macro_test"] - tabla_test.loc[0, "f1_macro_test"]
dif_acc = tabla_test.loc[1, "exactitud_test"] - tabla_test.loc[0, "exactitud_test"]
print(tabla_test.round(4).to_string(index=False))
print("Δ F1 macro (propuesta - base):", round(dif_f1, 4))
print("Δ exactitud (propuesta - base):", round(dif_acc, 4))

tabla_test.to_csv(DIR_P3 / "test_metrics.csv", index=False)

# Predicciones por muestra (para poder auditar después)
pred_df = pd.DataFrame({
    "indice_dataset": pos_test,
    "y_real": y_test,
    "y_pred_base": predicciones["Base (KNN, 64 car.)"],
    "y_pred_propuesta": predicciones["Propuesta (PCA + KNN)"],
})
pred_df.to_csv(DIR_P3 / "test_predictions.csv", index=False)

# %% Métricas por clase (F1 por dígito)
filas_clase = []
for nombre, y_pred in predicciones.items():
    reporte = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    for digito in range(10):
        r = reporte[str(digito)]
        filas_clase.append({"modelo": nombre, "clase": digito, "precision": r["precision"],
                            "recall": r["recall"], "f1": r["f1-score"], "soporte": int(r["support"])})
por_clase = pd.DataFrame(filas_clase)
por_clase.to_csv(DIR_P3 / "test_per_class_metrics.csv", index=False)
print(por_clase.pivot(index="clase", columns="modelo", values="f1").round(3))

# %% [markdown]
# ## 3. Matrices de confusión (cmap='magma')

# %% Calcular y guardar matrices
matrices = {}
for nombre, y_pred in predicciones.items():
    matrices[nombre] = confusion_matrix(y_test, y_pred, labels=list(range(10)))
    etiqueta = "base" if nombre.startswith("Base") else "propuesta"
    pd.DataFrame(matrices[nombre]).to_csv(DIR_P3 / ("confusion_" + etiqueta + ".csv"))


def top_confusiones(matriz, n=5):
    # Devuelve las n confusiones (fuera de la diagonal) más frecuentes
    lista = []
    for real in range(10):
        for pred in range(10):
            if real != pred and matriz[real, pred] > 0:
                lista.append({"real": real, "predicho": pred, "cuenta": int(matriz[real, pred])})
    lista = sorted(lista, key=lambda d: d["cuenta"], reverse=True)
    return lista[:n]


filas_conf = []
for nombre, matriz in matrices.items():
    print("\nConfusiones principales:", nombre)
    for c in top_confusiones(matriz, 6):
        print("  real", c["real"], "-> predicho", c["predicho"], ":", c["cuenta"])
        filas_conf.append({"modelo": nombre, **c})
pd.DataFrame(filas_conf).to_csv(DIR_P3 / "top_confusions.csv", index=False)

# %% Figura de las dos matrices (misma escala de color para poder compararlas)
vmax = max(matrices[n].max() for n in matrices)
fig, ejes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
for eje, (nombre, matriz) in zip(ejes, matrices.items()):
    sns.heatmap(matriz, annot=True, fmt="d", cmap="magma", vmin=0, vmax=vmax,
                xticklabels=range(10), yticklabels=range(10), cbar=True,
                annot_kws={"size": 10}, linewidths=0.4, linecolor="#222222", ax=eje)
    f1 = f1_score(y_test, predicciones[nombre], average="macro")
    eje.set_title(nombre + "\nF1 macro test = " + format(f1, ".4f") +
                  " · errores = " + str(int((predicciones[nombre] != y_test).sum())))
    eje.set_xlabel("Clase predicha")
    eje.set_ylabel("Clase real")

from matplotlib.patches import Rectangle
m_base, m_prop = list(matrices.values())
difieren = np.argwhere((m_base != m_prop) & ~np.eye(10, dtype=bool))
for eje in ejes:
    for fila, col in difieren:
        eje.add_patch(Rectangle((col, fila), 1, 1, fill=False, edgecolor="cyan", lw=2.5))
fig.text(0.5, -0.02, "Recuadro cian: celdas fuera de la diagonal que difieren entre los dos modelos",
         ha="center", fontsize=10)

fig.suptitle("Matrices de confusión en la prueba reservada (360 imágenes)", fontsize=14, fontweight="bold")
fig.savefig(DIR_PLOTS / "pareja3_matrices_confusion_test.png", bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 4. Tiempos de predicción en test
#
# Protocolo del PDF: 1 calentamiento descartado, 5 mediciones y la mediana es el tiempo que se reporta.
# Mismo bloque de 360 imágenes, `algorithm='brute'` en ambos. Las 5 mediciones son repeticiones de
# cronómetro, no repeticiones de validación. La propuesta incluye el costo de proyectar con PCA.

# %% Función de tiempos (la del PDF)
def medir_tiempo_prediccion(modelo, X, n_mediciones=N_MEDICIONES):
    # 1 calentamiento (se descarta)
    _ = modelo.predict(X)
    tiempos = []
    for _ in range(n_mediciones):
        t0 = time.perf_counter()
        _ = modelo.predict(X)
        t1 = time.perf_counter()
        tiempos.append((t1 - t0) * 1000)   # a milisegundos
    return tiempos


filas_tiempo = []
for nombre, modelo in modelos.items():
    tiempos = medir_tiempo_prediccion(modelo, X_test)
    mediana = float(np.median(tiempos))
    fila = {"modelo": nombre, "dimension": dims[nombre], "mediana_ms": mediana}
    for i in range(N_MEDICIONES):
        fila["medicion_" + str(i + 1) + "_ms"] = tiempos[i]
    filas_tiempo.append(fila)

tabla_tiempo = pd.DataFrame(filas_tiempo)
print(tabla_tiempo.round(4).to_string(index=False))
tabla_tiempo.to_csv(DIR_P3 / "test_prediction_times.csv", index=False)

cv_base = pd.read_csv(DIR_P1 / "base_summary.csv")
cv_prop = pd.read_csv(DIR_P2 / "pca_summary.csv")
t_b = cv_base[cv_base["k"] == K_BASE].iloc[0]
t_p = cv_prop[np.isclose(cv_prop["variance_target"], VARIANZA_PROP) & (cv_prop["k"] == K_PROP)].iloc[0]
tiempos_cv = pd.DataFrame([
    {"modelo": "Base", "dimension": 64,
     "cv_ms_media": t_b["prediction_ms_median_mean"], "cv_ms_de": t_b["prediction_ms_median_std"]},
    {"modelo": "Propuesta", "dimension": dim_prop,
     "cv_ms_media": t_p["prediction_ms_median_mean"], "cv_ms_de": t_p["prediction_ms_median_std"]},
])
tiempos_cv.to_csv(DIR_P3 / "tiempos_cv_seleccionadas.csv", index=False)
print(tiempos_cv.round(3).to_string(index=False))

# %% Figura de tiempos (puntos = las 5 mediciones, barra = mediana)
fig, eje = plt.subplots(figsize=(8, 5), constrained_layout=True)
nombres = list(tabla_tiempo["modelo"])
medianas = list(tabla_tiempo["mediana_ms"])
eje.bar(nombres, medianas, color=["#2878B5", "#D9822B"], alpha=0.85, width=0.5)
for i in range(len(nombres)):
    puntos = [tabla_tiempo.loc[i, "medicion_" + str(j + 1) + "_ms"] for j in range(N_MEDICIONES)]
    eje.scatter([i] * N_MEDICIONES, puntos, color="black", s=18, zorder=5)
    # la etiqueta va dentro de la barra, así no se tapa con los puntos de las mediciones
    eje.text(i, medianas[i] / 2, format(medianas[i], ".2f") + " ms", ha="center", va="center",
             fontsize=12, color="white", fontweight="bold")
eje.set_ylabel("Tiempo de predicción de 360 imágenes (ms)")
eje.set_title("Tiempo de predicción en test (mediana de 5 mediciones)")
fig.savefig(DIR_PLOTS / "pareja3_tiempos_prediccion_test.png", bbox_inches="tight")
plt.show()

# %% Resumen final: compresión, velocidad y F1
resumen = {
    "base": {"k": K_BASE, "dimension": dim_base,
             "f1_macro_test": float(tabla_test.loc[0, "f1_macro_test"]),
             "exactitud_test": float(tabla_test.loc[0, "exactitud_test"]),
             "mediana_ms": float(tabla_tiempo.loc[0, "mediana_ms"])},
    "propuesta": {"k": K_PROP, "varianza": VARIANZA_PROP, "dimension": dim_prop,
                  "f1_macro_test": float(tabla_test.loc[1, "f1_macro_test"]),
                  "exactitud_test": float(tabla_test.loc[1, "exactitud_test"]),
                  "mediana_ms": float(tabla_tiempo.loc[1, "mediana_ms"])},
    "delta_f1_macro_test": float(dif_f1),
    "delta_exactitud_test": float(dif_acc),
    "prueba_usada_para_seleccion": False,
    "semilla_split": SEMILLA_SPLIT,
    "semillas_cv": SEMILLAS_CV,
}

equipo = {
    "sistema": platform.platform(),
    "procesador": platform.processor() or "no disponible",
    "nucleos_logicos": os.cpu_count(),
    "python": platform.python_version(),
    "tamano_lote_test": int(X_test.shape[0]),
    "algoritmo_vecinos": "brute",
}
resumen["equipo_tiempos"] = equipo

with open(DIR_P3 / "pareja3_summary.json", "w", encoding="utf-8") as archivo:
    json.dump(resumen, archivo, indent=2, ensure_ascii=False)
print(json.dumps(resumen, indent=2, ensure_ascii=False))

# %% [markdown]
# > Este análisis es meramente descriptivo y no cuenta con apoyo inferencial. Las medias y
# > desviaciones estándar resumen las evaluaciones realizadas; no demuestran diferencias
# > estadísticamente significativas, equivalencia ni superioridad general.
#
# Ojo: la media de validación de la configuración seleccionada se usó para elegirla y
# puede ser optimista; la prueba reservada es la comprobación final. Con 360 imágenes, una
# diferencia de 1–2 errores es muy pequeña y no debe leerse como superioridad.
