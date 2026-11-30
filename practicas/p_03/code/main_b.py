#!/usr/bin/env python
# coding: utf-8

# # Proyecto 1 · Variante A — Pareja 1: datos, validación y KNN base
# 
# ## Alcance de esta entrega
# 
# Este notebook implementa el bloque asignado a **pareja 1**: carga y caracterización de `load_digits()`, normalización fija de píxeles, partición estratificada desarrollo/prueba, persistencia de índices y folds, y evaluación del modelo base KNN mediante validación cruzada repetida. Se informan métricas de entrenamiento y validación, dimensiones, tiempos de predicción y variabilidad descriptiva.
# 
# La pregunta experimental integrada es si PCA puede reducir la dimensión y el costo de predicción de KNN conservando su F1 macro. Las 64 intensidades de una imagen 8×8 son la representación inicial; parte de esa dimensión puede ser redundante o poco informativa, hipótesis que pareja 2 evaluará sin asumir que PCA necesariamente mejora el clasificador.
# 
# La prueba se mantiene reservada: aquí **no se ajusta, compara ni selecciona** ningún modelo usando sus predicciones. La evaluación final en test corresponde a pareja 3. La comparación PCA+KNN y las diferencias pareadas completas se incorporan cuando pareja 2 produzca sus resultados sobre estos mismos folds.
# 
# > Alcance estadístico: análisis descriptivo. Las medias y desviaciones estándar no constituyen una prueba de hipótesis ni evidencian significancia, equivalencia o superioridad general.

# In[7]:


from pathlib import Path
import json
import math
import platform
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# Buscar la raíz desde cwd permite ejecutar el notebook desde la raíz o una subcarpeta.
PROJECT_RELATIVE_PATH = Path("practicas") / "p_03"
PROJECT_ROOT = next(
    (
        candidate
        for candidate in (Path.cwd(), *Path.cwd().parents)
        if (candidate / PROJECT_RELATIVE_PATH / "readme.md").is_file()
    ),
    None,
)
if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Ejecuta el notebook desde una carpeta dentro del repositorio."
    )

PROJECT_DIR = PROJECT_ROOT / PROJECT_RELATIVE_PATH
REPORT_DIR = PROJECT_DIR / "report"
PLOTS_DIR = REPORT_DIR / "plots"
RESULTS_DIR = PROJECT_DIR / "results" / "pareja_1"
for output_dir in (REPORT_DIR, PLOTS_DIR, RESULTS_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)

# Parámetros fijados por el protocolo; no se optimizan mirando el conjunto de prueba.
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
N_REPEATS = 3
K_VALUES = (1, 3, 5, 7)
PIXEL_INTENSITY_MAX = 16.0  # Máximo definido por la escala conocida de load_digits: [0, 16].
N_TIMING_MEASUREMENTS = 5
SELECTION_TOLERANCE = 0.005

# Estética clara para que etiquetas, rejilla y colores sigan siendo legibles al proyectar.
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("colorblind")
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "axes.titleweight": "bold",
        "axes.labelcolor": "#263238",
        "text.color": "#263238",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

print(f"Python: {platform.python_version()}")
print("scikit-learn:", sklearn.__version__)
print("numpy:", np.__version__)
print("pandas:", pd.__version__)
print("matplotlib:", matplotlib.__version__)
print("seaborn:", sns.__version__)
print(f"Directorio de trabajo: {Path.cwd()}")
print(f"Raíz del proyecto: {PROJECT_ROOT}")
print(f"Resultados de pareja 1: {RESULTS_DIR}")


# ## 1. Datos, atributos y escala de los píxeles
# 
# `load_digits()` contiene imágenes en escala de grises de **8 × 8** píxeles. Al aplanar cada imagen se obtiene un vector de **64 atributos**, uno por píxel, y la etiqueta es un dígito entre 0 y 9. El código consulta las dimensiones, tipos y rangos reales en ejecución; no copia ejemplos ni filas a mano.
# 
# La intensidad observada está en el rango conocido `[0, 16]`. Se aplica la transformación fija
# 
# $$
#  x_{ij}^{(norm)} = \frac{x_{ij}}{16},
# $$
# 
# donde `i` identifica una imagen y `j` uno de sus píxeles. Así cada atributo queda en `[0, 1]`. El divisor es una propiedad conocida de la escala del conjunto, no un parámetro estimado con los datos; no se ajusta un escalador usando validación o prueba. La división por una constante positiva preserva el orden relativo de las intensidades y expresa las distancias en una escala común.
# 
# La cuadrícula de ejemplos muestra una imagen por clase para relacionar los 64 valores con el problema de clasificación. El gráfico de conteos es una comprobación descriptiva de la distribución de clases.

# In[8]:


digits = load_digits()
X_raw = np.asarray(digits.data)
y = np.asarray(digits.target)
images = np.asarray(digits.images)

# Validar que la estructura del dataset corresponde a imágenes 8x8 aplanadas.
if X_raw.ndim != 2 or images.ndim != 3 or images.shape[1:] != (8, 8):
    raise ValueError(f"Estructura inesperada: data={X_raw.shape}, images={images.shape}")
if X_raw.shape[0] != y.shape[0] or X_raw.shape[0] != images.shape[0]:
    raise ValueError("El número de imágenes, vectores y etiquetas no coincide.")
if float(np.min(X_raw)) < 0 or float(np.max(X_raw)) > PIXEL_INTENSITY_MAX:
    raise ValueError("Las intensidades no cumplen el rango esperado [0, 16].")

# Normalización determinista con la escala fija documentada, sin estimar parámetros.
X = X_raw.astype(np.float64, copy=False) / PIXEL_INTENSITY_MAX
class_values, class_counts = np.unique(y, return_counts=True)

print(f"X_raw: dimensiones={X_raw.shape}, tipo={X_raw.dtype}, rango=[{X_raw.min()}, {X_raw.max()}]")
print(f"X normalizada: dimensiones={X.shape}, tipo={X.dtype}, rango=[{X.min():.3f}, {X.max():.3f}]")
print(f"y: dimensiones={y.shape}, tipo={y.dtype}, clases={class_values.tolist()}")
print(f"images: dimensiones={images.shape}, tipo={images.dtype}")
print(f"Número de observaciones: {X.shape[0]:,}; atributos por observación: {X.shape[1]}")

display(
    pd.DataFrame(
        {
            "dígito": class_values,
            "n": class_counts,
            "proporción": class_counts / class_counts.sum(),
        }
    ).style.format({"proporción": "{:.1%}"})
)

# Una observación representativa por clase: la primera que aparece en el dataset.
fig, axes = plt.subplots(2, 5, figsize=(12, 5), constrained_layout=True)
for ax, digit in zip(axes.flat, class_values):
    sample_position = int(np.flatnonzero(y == digit)[0])
    ax.imshow(images[sample_position], cmap="mako", vmin=0, vmax=PIXEL_INTENSITY_MAX)
    ax.set_title(f"Dígito {digit}")
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Ejemplos de imágenes del conjunto Digits", fontsize=15, fontweight="bold")
fig.savefig(PLOTS_DIR / "digits_ejemplos.png", bbox_inches="tight")
plt.show()


# ## 2. Partición desarrollo/prueba y validación cruzada
# 
# Se reserva una partición estratificada del 20 % como **prueba final** y el 80 % restante como desarrollo. Para mantener los índices originales, primero se separan posiciones de `X` y `y` con `train_test_split`; se usa `stratify=y` para conservar aproximadamente la proporción de las diez clases en ambas partes.
# 
# En desarrollo se aplica `RepeatedStratifiedKFold` con 5 pliegues y 3 repeticiones: cada observación de desarrollo aparece una vez en validación por repetición, para un total de $5\times3=15$ evaluaciones. La semilla raíz 42 controla el generador repetido completo. Los índices concretos de cada pliegue se guardan, y son la referencia exacta para que pareja 2 evalúe PCA+KNN sin regenerar divisiones.
# 
# En cada fold, el modelo se ajusta solo con `X_train_fold`; las métricas de validación solo se calculan sobre `X_validation_fold`. El conjunto de prueba permanece fuera de la selección. Los tamaños esperados se calculan desde el tamaño real del dataset (incluyendo el redondeo de `test_size`), y se imprimen dimensiones y conteos por clase para comprobar la partición.

# In[9]:


sample_indices = np.arange(y.size)
development_indices, test_indices = train_test_split(
    sample_indices,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE,
)
X_development, y_development = X[development_indices], y[development_indices]
X_test_reserved, y_test_reserved = X[test_indices], y[test_indices]

expected_test_size = math.ceil(y.size * TEST_SIZE)
if test_indices.size != expected_test_size:
    raise AssertionError(
        f"Tamaño de prueba inesperado: {test_indices.size}; esperado por el protocolo: {expected_test_size}."
    )
if development_indices.size + test_indices.size != y.size:
    raise AssertionError("La partición no conserva todas las observaciones.")

cv = RepeatedStratifiedKFold(
    n_splits=N_SPLITS,
    n_repeats=N_REPEATS,
    random_state=RANDOM_STATE,
)
cv_splits = list(cv.split(X_development, y_development))
if len(cv_splits) != N_SPLITS * N_REPEATS:
    raise AssertionError("La validación no produjo el número esperado de folds.")

fold_records = []
for fold_number, (train_positions, validation_positions) in enumerate(cv_splits):
    repetition = fold_number // N_SPLITS + 1
    fold_in_repetition = fold_number % N_SPLITS + 1
    fold_records.append(
        {
            "fold_id": f"rep-{repetition}-fold-{fold_in_repetition}",
            "repetition": repetition,
            "fold_in_repetition": fold_in_repetition,
            "train_development_positions": train_positions.tolist(),
            "validation_development_positions": validation_positions.tolist(),
            "train_sample_indices": development_indices[train_positions].tolist(),
            "validation_sample_indices": development_indices[validation_positions].tolist(),
        }
    )

indices_artifact = {
    "dataset": "sklearn.datasets.load_digits",
    "dataset_observations": int(y.size),
    "protocol": {
        "test_size": TEST_SIZE,
        "stratified": True,
        "random_state": RANDOM_STATE,
        "cv_class": "RepeatedStratifiedKFold",
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "cv_random_state": RANDOM_STATE,
        "repetition_seed_records": [
            {"repetition": repetition, "root_random_state": RANDOM_STATE, "independent_seed": False}
            for repetition in range(1, N_REPEATS + 1)
        ],
        "seed_note": (
            "La semilla 42 inicializa el generador de RepeatedStratifiedKFold para las tres repeticiones; "
            "los índices realizados se persisten abajo como referencia exacta."
        ),
    },
    "development_sample_indices": development_indices.tolist(),
    "test_sample_indices": test_indices.tolist(),
    "folds": fold_records,
}
INDICES_PATH = RESULTS_DIR / "indices.json"
INDICES_PATH.write_text(json.dumps(indices_artifact, indent=2), encoding="utf-8")

print(f"X desarrollo: dimensiones={X_development.shape}, tipo={X_development.dtype}")
print(f"X prueba reservada: dimensiones={X_test_reserved.shape}, tipo={X_test_reserved.dtype}")
print(f"y desarrollo: dimensiones={y_development.shape}, tipo={y_development.dtype}")
print(f"y prueba reservada: dimensiones={y_test_reserved.shape}, tipo={y_test_reserved.dtype}")
print(f"Observaciones: total={y.size:,}; desarrollo={y_development.size:,}; prueba={y_test_reserved.size:,}")
print(f"Índices y folds guardados en: {INDICES_PATH}")

# Verificar y documentar los conteos de clase; la prueba solo se describe, no se usa para elegir.
class_distribution = pd.DataFrame({"dígito": class_values})
for partition_name, labels in (("Desarrollo", y_development), ("Prueba reservada", y_test_reserved)):
    counts = pd.Series(labels).value_counts().reindex(class_values, fill_value=0)
    class_distribution[partition_name] = counts.to_numpy()
display(class_distribution)

class_distribution_long = class_distribution.melt(
    id_vars="dígito", var_name="Partición", value_name="Observaciones"
)
fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
sns.barplot(
    data=class_distribution_long,
    x="dígito",
    y="Observaciones",
    hue="Partición",
    palette=["#2878B5", "#F28E2B"],
    ax=ax,
)
ax.set(title="Conteo por clase después de la partición estratificada", xlabel="Dígito", ylabel="Número de imágenes")
ax.legend(title="Subconjunto", frameon=False)
fig.savefig(PLOTS_DIR / "conteo_clases_split.png", bbox_inches="tight")
plt.show()

# Diagrama del protocolo, no una evaluación adicional: prueba queda aislada de la CV.
fig, ax = plt.subplots(figsize=(12, 4.8), constrained_layout=True)
ax.set_xlim(0, 12)
ax.set_ylim(0, 5)
ax.axis("off")

def add_box(x, y, width, height, text, color, fontsize=11):
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#17212B",
        bbox={"boxstyle": "round,pad=0.7", "facecolor": color, "edgecolor": "#FFFFFF", "linewidth": 1.5},
    )

add_box(0.3, 1.8, 2.2, 1.4, f"Digits completo\n{y.size:,} imágenes", "#E8EEF4")
add_box(3.2, 2.9, 3.2, 1.25, f"Desarrollo\n{y_development.size:,} · selección por CV", "#A9D6E5")
add_box(7.1, 2.9, 4.3, 1.25, f"RepeatedStratifiedKFold\n{N_SPLITS} folds × {N_REPEATS} repeticiones", "#CDEAC0")
add_box(3.2, 0.65, 3.2, 1.15, f"Prueba reservada\n{y_test_reserved.size:,} · no consultar para elegir", "#F8D7DA")
ax.annotate("", xy=(3.05, 3.5), xytext=(2.6, 2.8), arrowprops={"arrowstyle": "->", "lw": 2, "color": "#52616B"})
ax.annotate("", xy=(3.05, 1.2), xytext=(2.6, 2.2), arrowprops={"arrowstyle": "->", "lw": 2, "color": "#52616B"})
ax.annotate("", xy=(6.95, 3.5), xytext=(6.55, 3.5), arrowprops={"arrowstyle": "->", "lw": 2, "color": "#52616B"})
ax.text(6, 4.7, "Diseño experimental y prevención de fuga de información", ha="center", fontsize=15, fontweight="bold")
ax.text(9.25, 2.15, "El fold de validación no participa\nen el ajuste de ese fold", ha="center", fontsize=10, color="#334E68")
fig.savefig(PLOTS_DIR / "flujo_validacion.png", bbox_inches="tight")
plt.show()


# ## 3. Algoritmo base: K-Nearest Neighbors
# 
# KNN es un método basado en instancias: para una observación nueva $x$, localiza los $k$ puntos de entrenamiento más cercanos y asigna la clase más votada. La distancia euclidiana usada aquí es
# 
# $$
#  d(x,z)=\sqrt{\sum_{j=1}^{D}(x_j-z_j)^2},
# $$
# 
# donde $D=64$ es el número de píxeles. `metric="minkowski", p=2` representa esta distancia; `weights="uniform"` asigna un voto a cada vecino; `algorithm="brute"` calcula las distancias de forma uniforme y es la opción exigida para que pareja 2 compare con la misma estrategia computacional. Se prueban los cuatro valores `k ∈ {1, 3, 5, 7}` indicados por el protocolo.
# 
# Para cada fold se calcula F1 macro y exactitud, tanto sobre el propio entrenamiento como sobre validación. F1 macro da el mismo peso a cada clase:
# 
# $$
# F1_c=\frac{2\,P_cR_c}{P_c+R_c},\qquad
# F1_{macro}=\frac{1}{C}\sum_{c=1}^{C}F1_c,
# $$
# 
# con precisión $P_c=TP_c/(TP_c+FP_c)$, recall $R_c=TP_c/(TP_c+FN_c)$ y $C=10$ clases. La exactitud es el número de predicciones correctas dividido por el total. La métrica principal es F1 macro; exactitud es secundaria.
# 
# El tiempo de inferencia se mide solo en el bloque de validación: una predicción de calentamiento descartada y luego cinco mediciones con `perf_counter`; la **mediana** de esas cinco es el tiempo de ese fold. Las mediciones repetidas de cronómetro no son folds independientes. El ajuste y el tiempo de entrenamiento no forman parte de esta medida. F1 de entrenamiento puede ser optimista (especialmente con `k=1`, porque cada punto es su propio vecino al predecir el train), por lo que la comparación de generalización se basa en validación.

# In[10]:


def measure_prediction_time_ms(estimator, X_batch, n_measurements=N_TIMING_MEASUREMENTS):
    """Retorna las mediciones de predict en ms, tras una llamada de calentamiento descartada."""
    estimator.predict(X_batch)  # Calentamiento: no se incluye en el resumen del fold.
    measured_ms = []
    for _ in range(n_measurements):
        start = time.perf_counter()
        estimator.predict(X_batch)
        measured_ms.append((time.perf_counter() - start) * 1_000)
    return measured_ms

fold_metric_rows = []
for fold_number, ((train_positions, validation_positions), fold_info) in enumerate(
    zip(cv_splits, fold_records), start=1
):
    X_train_fold = X_development[train_positions]
    y_train_fold = y_development[train_positions]
    X_validation_fold = X_development[validation_positions]
    y_validation_fold = y_development[validation_positions]

    for k in K_VALUES:
        # Pipeline mantiene una interfaz homogénea con la futura propuesta PCA + KNN.
        model = Pipeline(
            [
                (
                    "knn",
                    KNeighborsClassifier(
                        n_neighbors=k,
                        metric="minkowski",
                        p=2,
                        weights="uniform",
                        algorithm="brute",
                    ),
                )
            ]
        )
        model.fit(X_train_fold, y_train_fold)
        train_predictions = model.predict(X_train_fold)
        validation_predictions = model.predict(X_validation_fold)
        timing_measurements_ms = measure_prediction_time_ms(model, X_validation_fold)

        fold_metric_rows.append(
            {
                "fold_id": fold_info["fold_id"],
                "repetition": fold_info["repetition"],
                "fold_in_repetition": fold_info["fold_in_repetition"],
                "family": "base",
                "k": k,
                "n_features": X_train_fold.shape[1],
                "n_train": y_train_fold.size,
                "n_validation": y_validation_fold.size,
                "f1_macro_train": f1_score(y_train_fold, train_predictions, average="macro", zero_division=0),
                "accuracy_train": accuracy_score(y_train_fold, train_predictions),
                "f1_macro_validation": f1_score(
                    y_validation_fold, validation_predictions, average="macro", zero_division=0
                ),
                "accuracy_validation": accuracy_score(y_validation_fold, validation_predictions),
                "prediction_ms_median": float(np.median(timing_measurements_ms)),
                **{
                    f"prediction_ms_measurement_{measurement_number}": timing
                    for measurement_number, timing in enumerate(timing_measurements_ms, start=1)
                },
            }
        )

fold_metrics = pd.DataFrame(fold_metric_rows)
if fold_metrics.shape[0] != len(cv_splits) * len(K_VALUES):
    raise AssertionError("No se generó una fila por configuración y fold.")
FOLD_METRICS_PATH = RESULTS_DIR / "base_fold_metrics.csv"
fold_metrics.to_csv(FOLD_METRICS_PATH, index=False)
print(f"Evaluaciones registradas: {len(fold_metrics)} (= {len(cv_splits)} folds × {len(K_VALUES)} valores de k)")
print(f"Dimensión por fold: {sorted(fold_metrics['n_features'].unique().tolist())}")
print(f"Métricas por fold guardadas en: {FOLD_METRICS_PATH}")
display(fold_metrics.head(8).style.format(precision=4))


# ## 4. Resumen descriptivo y regla para seleccionar la línea base
# 
# Cada configuración tiene 15 resultados, uno por fold. Para una métrica $m$, se calcula la media $\bar m=\sum_{r=1}^{15}m_r/15$ y la desviación estándar **muestral**
# 
# $$
# s_m=\sqrt{\frac{\sum_{r=1}^{15}(m_r-\bar m)^2}{15-1}}.
# $$
# 
# Se muestra `media ± DE` para distinguir el nivel medio del rendimiento y su dispersión entre folds; no se combinan folds, métricas o configuraciones en una única media.
# 
# La selección base sigue la regla del README: primero identificar el mayor F1 macro medio; considerar dentro del margen $\Delta=0.005$ las configuraciones cuya media queda a no más de ese umbral del máximo; para la familia base todas tienen 64 atributos, por lo que no se aplica el desempate por dimensión; entre las candidatas se prefiere menor DE de F1 y luego menor `k`. Esta regla selecciona usando validación solamente. La selección de la propuesta PCA es responsabilidad de pareja 2 y no puede completarse hasta tener sus resultados.
# 
# Para comparar posteriormente PCA+KNN con la base, la diferencia debe calcularse sobre el mismo fold:
# 
# $$
# \Delta m_r = m_{r, propuesta} - m_{r, base},\qquad
# \overline{\Delta m}=\frac{1}{R}\sum_{r=1}^{R}\Delta m_r.
# $$
# 
# La DE muestral se calcula sobre las diferencias fold a fold, no restando medias ni mezclando folds. El helper del siguiente bloque exige emparejamiento uno-a-uno por `fold_id` y `k`. Todavía no se ejecuta porque pareja 2 aún no ha generado las métricas de propuesta; no se crean valores sustitutos.

# In[11]:


def mean_sample_std(values):
    """Media y DE muestral (ddof=1) de una serie de folds."""
    return pd.Series({"mean": values.mean(), "std": values.std(ddof=1)})

metric_columns = (
    "f1_macro_train",
    "accuracy_train",
    "f1_macro_validation",
    "accuracy_validation",
    "prediction_ms_median",
)
summary_rows = []
for k, group in fold_metrics.groupby("k", sort=True):
    row = {"family": "base", "k": int(k), "n_features": int(group["n_features"].iloc[0])}
    for metric in metric_columns:
        statistics = mean_sample_std(group[metric])
        row[f"{metric}_mean"] = float(statistics["mean"])
        row[f"{metric}_std"] = float(statistics["std"])
    summary_rows.append(row)

base_summary = pd.DataFrame(summary_rows).sort_values("k").reset_index(drop=True)
max_validation_f1 = base_summary["f1_macro_validation_mean"].max()
base_candidates = base_summary.loc[
    max_validation_f1 - base_summary["f1_macro_validation_mean"] <= SELECTION_TOLERANCE
].copy()
# D=64 en todos: se omite dimensión y se desempata por DE de F1 y luego k.
base_candidates = base_candidates.sort_values(
    ["f1_macro_validation_std", "k"], ascending=[True, True], kind="stable"
)
selected_base = base_candidates.iloc[0]

SUMMARY_PATH = RESULTS_DIR / "base_summary.csv"
SELECTION_PATH = RESULTS_DIR / "selected_base.json"
base_summary.to_csv(SUMMARY_PATH, index=False)
SELECTION_PATH.write_text(
    json.dumps(
        {
            "selected_family": "base",
            "selected_k": int(selected_base["k"]),
            "n_features": int(selected_base["n_features"]),
            "selection_metric": "mean validation macro F1",
            "selection_tolerance": SELECTION_TOLERANCE,
            "tie_breaking": ["same dimension for all base models", "lower sample SD of validation macro F1", "lower k"],
            "test_used_for_selection": False,
        },
        indent=2,
    ),
    encoding="utf-8",
)

summary_display = base_summary.copy()
for metric in metric_columns:
    summary_display[metric] = summary_display.apply(
        lambda row, name=metric: f"{row[f'{name}_mean']:.4f} ± {row[f'{name}_std']:.4f}", axis=1
    )
summary_display = summary_display[["family", "k", "n_features", *metric_columns]]
display(summary_display.rename(columns={
    "family": "Familia", "k": "k", "n_features": "D",
    "f1_macro_train": "F1 macro train (media ± DE)",
    "accuracy_train": "Exactitud train (media ± DE)",
    "f1_macro_validation": "F1 macro validación (media ± DE)",
    "accuracy_validation": "Exactitud validación (media ± DE)",
    "prediction_ms_median": "Predicción validación ms (media ± DE)",
}))
print(
    f"Mejor base según validación: k={int(selected_base['k'])}, D={int(selected_base['n_features'])}, "
    f"F1 macro={selected_base['f1_macro_validation_mean']:.4f} ± "
    f"{selected_base['f1_macro_validation_std']:.4f}."
)
print(f"Candidatas dentro de Δ≤{SELECTION_TOLERANCE}: k={base_candidates['k'].astype(int).tolist()}")
print(f"Resumen guardado en: {SUMMARY_PATH}")
print(f"Selección base guardada en: {SELECTION_PATH}")


def paired_difference_summary(proposal_folds, baseline_folds):
    """Resume propuesta - base por fold, usando F1 macro y exactitud de validación."""
    join_keys = ["fold_id", "k"]
    paired_metrics = ["f1_macro_validation", "accuracy_validation"]
    required_columns = set(join_keys + paired_metrics)
    for frame_name, frame in (("proposal_folds", proposal_folds), ("baseline_folds", baseline_folds)):
        missing = required_columns.difference(frame.columns)
        if missing:
            raise ValueError(f"{frame_name} no contiene columnas requeridas: {sorted(missing)}")

    paired = proposal_folds[join_keys + paired_metrics].merge(
        baseline_folds[join_keys + paired_metrics],
        on=join_keys,
        how="outer",
        suffixes=("_proposal", "_base"),
        validate="one_to_one",
        indicator=True,
    )
    if not paired["_merge"].eq("both").all():
        raise ValueError("Propuesta y base deben contener exactamente los mismos folds y valores de k.")
    if len(paired) != N_SPLITS * N_REPEATS:
        raise ValueError(f"Se esperaban {N_SPLITS * N_REPEATS} pares; se recibieron {len(paired)}.")

    differences = paired[join_keys].copy()
    for metric in paired_metrics:
        differences[f"delta_{metric}"] = paired[f"{metric}_proposal"] - paired[f"{metric}_base"]
    difference_summary = differences.groupby("k")[[f"delta_{metric}" for metric in paired_metrics]].agg(["mean", "std"])
    return differences, difference_summary


# ## 5. Figuras de resultados de la línea base
# 
# El gráfico de la izquierda compara el F1 macro de validación para cada `k`; el de la derecha muestra la exactitud secundaria. Los puntos son medias de 15 folds y las barras representan **±1 desviación estándar muestral** entre folds, no intervalos de confianza. Las series se mantienen separadas porque sus escalas e interpretación son distintas.
# 
# La figura de tiempo presenta la media y DE de las 15 medianas por fold; cada mediana proviene de cinco cronometrajes tras un calentamiento descartado. El cronometraje es orientativo y depende del equipo y su carga. No se usa para seleccionar el modelo base. Todos los archivos se escriben debajo de `practicas/p_03/report/plots/` para incorporarlos al informe.

# In[12]:


k_axis = base_summary["k"].to_numpy()
selected_k = int(selected_base["k"])
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
plot_specs = (
    ("f1_macro_validation", "F1 macro en validación", "F1 macro"),
    ("accuracy_validation", "Exactitud en validación", "Exactitud"),
)
for ax, (metric, title, ylabel) in zip(axes, plot_specs):
    means = base_summary[f"{metric}_mean"].to_numpy()
    stds = base_summary[f"{metric}_std"].to_numpy()
    ax.errorbar(k_axis, means, yerr=stds, fmt="o-", color="#2878B5", capsize=5, linewidth=2, markersize=7)
    ax.scatter([selected_k], [means[k_axis.tolist().index(selected_k)]], s=130, marker="*", color="#F28E2B", zorder=4, label="Base seleccionada")
    ax.set(title=title, xlabel="Número de vecinos k", ylabel=ylabel, xticks=k_axis)
    ax.set_ylim(max(0, float(np.min(means - stds)) - 0.035), min(1.02, float(np.max(means + stds)) + 0.035))
    ax.legend(frameon=False)
fig.suptitle("KNN base · media ± DE muestral en validación cruzada", fontsize=15, fontweight="bold")
fig.savefig(PLOTS_DIR / "knn_base_metricas_cv.png", bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
time_means = base_summary["prediction_ms_median_mean"].to_numpy()
time_stds = base_summary["prediction_ms_median_std"].to_numpy()
ax.errorbar(k_axis, time_means, yerr=time_stds, fmt="o-", color="#5B8E7D", capsize=5, linewidth=2, markersize=7)
ax.set(title="Tiempo de predicción del KNN base", xlabel="Número de vecinos k", ylabel="Mediana por fold (ms)", xticks=k_axis)
fig.suptitle("Media ± DE de 15 medianas; 5 mediciones cronometradas por fold", fontsize=12)
fig.savefig(PLOTS_DIR / "knn_base_tiempos_cv.png", bbox_inches="tight")
plt.show()

print("Figuras guardadas:")
for plot_path in sorted(PLOTS_DIR.glob("*.png")):
    print(f"- {plot_path.relative_to(PROJECT_DIR)} ({plot_path.stat().st_size:,} bytes)")


# ## 6. Interpretación y entrega para pareja 2
# 
# ### Lectura de resultados
# 
# La tabla anterior resume el comportamiento del KNN de 64 píxeles; F1 macro es el criterio de selección y exactitud, dispersión y tiempo son resultados complementarios. Una DE mayor indica mayor variación entre los folds realizados, no una prueba estadística. El rendimiento de entrenamiento se incluye para cumplir el protocolo, pero no sustituye la estimación en validación.
# 
# La media de validación de la configuración elegida se empleó para elegirla y puede ser optimista. La partición de prueba reservada ofrece una comprobación final independiente y debe evaluarse una sola vez por pareja 3, después de integrar las propuestas. Este notebook no calcula resultados de test ni afirma significancia.
# 
# ### Archivos persistidos
# 
# - `results/pareja_1/indices.json`: índices de desarrollo/prueba, posiciones locales de desarrollo y pares de índices train/validación para los 15 folds; incluye la semilla raíz 42 y parámetros CV.
# - `results/pareja_1/base_fold_metrics.csv`: 60 filas (`15 folds × 4 valores de k`) con métricas, dimensiones y cinco cronometrajes más su mediana por fold.
# - `results/pareja_1/base_summary.csv`: medias y DE muestrales para cada configuración base.
# - `results/pareja_1/selected_base.json`: selección de la línea base mediante F1 de validación y desempates especificados.
# - `report/plots/`: ejemplos de dígitos, conteos por clase, diagrama del protocolo, métricas y tiempos del KNN base.
# 
# ### Lo que sigue para pareja 2
# 
# 1. Leer `indices.json` y usar exactamente `train_development_positions` y `validation_development_positions` por `fold_id`; no volver a generar los folds. Las posiciones indexan `X_development` en el mismo orden de `development_sample_indices`.
# 2. En cada fold, ajustar dentro de un `Pipeline` `PCA(whiten=False)` y KNN con la misma distancia, voto uniforme y `algorithm="brute"`. Explorar las 12 combinaciones de varianza objetivo `{0.80, 0.90, 0.95}` y `k ∈ {1, 3, 5, 7}`; guardar `pca.n_components_` real por fold y métricas train/validación.
# 3. Calcular diferencias pareadas `propuesta − base` por el mismo `fold_id` y `k`, y resumir su media ± DE. Para seleccionar propuesta, aplicar el margen `Δ≤0.005`, menor dimensión, menor DE y menor `k` según el README.
# 4. Entregar a pareja 3 la configuración seleccionada y su dimensión; pareja 3 reentrena con todo desarrollo y hace la única evaluación final en el test reservado.
# 
# **Parámetros fijados y no explorados:** no se optimizan tamaño de prueba, número/repeticiones de folds, semilla, escala, métrica euclidiana, voto `distance`, ni algoritmos de búsqueda alternativos como `kd_tree`; se mantienen constantes para respetar el protocolo y comparar con pareja 2. La tolerancia de selección es `0.005`. La diferencia pareada PCA aún queda pendiente hasta que pareja 2 genere resultados; no debe inferirse a partir de esta línea base.
# 
# ### Fundamento matemático que continúa con pareja 2
# 
# En cada fold, PCA debe estimar la media de cada atributo únicamente con el entrenamiento, $\mu_j=\frac{1}{n}\sum_{i=1}^{n}x_{ij}$, centrarlo y formar la covarianza $S=Z^\top Z/(n-1)$. Sus autovectores $w_j$ son direcciones ortogonales y sus autovalores $\lambda_j$ cuantifican varianza en esas direcciones. Ordenando $\lambda_1\ge\cdots\ge\lambda_D$, la varianza acumulada retenida por los primeros $d$ componentes es
# 
# $$
# V_d=\frac{\sum_{j=1}^{d}\lambda_j}{\sum_{j=1}^{D}\lambda_j}.
# $$
# 
# Para un umbral $q\in\{0.80,0.90,0.95\}$, PCA conserva el menor $d$ tal que $V_d\ge q$. La representación es $Z W_d$; validación se centra y proyecta con la media y componentes aprendidos solo en train. `whiten=False` significa no dividir cada componente por su desviación, preservando la escala relativa de las distancias para KNN.
# 
# ### Advertencia obligatoria para el informe/presentación
# 
# > «Este análisis es meramente descriptivo y no cuenta con apoyo inferencial. Las medias y desviaciones estándar resumen las evaluaciones realizadas; no demuestran diferencias estadísticamente significativas, equivalencia ni superioridad general».
# 

# ==============================================================================
# BLOQUE PAREJA 2 — Pipeline PCA + KNN, diferencias pareadas y selección
# ==============================================================================

from sklearn.decomposition import PCA

PAIR2_RESULTS_DIR = PROJECT_DIR / "results" / "pareja_2"
PAIR2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PCA_VARIANCE_TARGETS = (0.80, 0.90, 0.95)
if "display" not in globals():
    display = print

# ## 6. Pareja 2: fundamento de PCA y reducción dimensional
#
# PCA es una transformación lineal no supervisada: no utiliza `y`. Para cada fold, estima la media de cada atributo solo con el train y centra los datos, `Z = X_train - mu`. La matriz de covarianza muestral es
#
# \[
# S = \frac{Z^\top Z}{n-1},
# \]
#
# donde `n` es el número de ejemplos del train del fold. Los autovectores de `S` son direcciones ortogonales (`componentes principales`) y los autovalores ordenados `lambda_1 >= ... >= lambda_D` cuantifican la varianza en cada dirección. La proporción acumulada que retienen los primeros `d` componentes es
#
# \[
# V_d = \frac{\sum_{j=1}^{d}\lambda_j}{\sum_{j=1}^{D}\lambda_j}.
# \]
#
# Para el umbral `q`, PCA conserva el menor `d` tal que `V_d >= q`; se prueban `q ∈ {0.80, 0.90, 0.95}`. La transformación del ejemplo es `z W_d`. Con `whiten=False` no se escala cada componente por separado, por lo que se conserva su magnitud relativa al calcular distancias KNN.
#
# La hipótesis —no una conclusión anticipada— es que una representación con menos dimensiones puede reducir ruido y acelerar KNN sin perder demasiada capacidad discriminativa. En cada fold se ajusta PCA **dentro del pipeline y solo sobre train**; validación únicamente se transforma. Así no se filtra información desde validación hacia los ejes principales.

# In[13]:


# Scree plot descriptivo en Light Mode: PCA se ajusta solo al train del primer fold, no a validación/test.
scree_train_positions, _ = cv_splits[0]
scree_pca = PCA(n_components=None, whiten=False, svd_solver="full")
scree_pca.fit(X_development[scree_train_positions])
cumulative_explained_variance = np.cumsum(scree_pca.explained_variance_ratio_)
scree_component_counts = {
    target: int(np.searchsorted(cumulative_explained_variance, target, side="left") + 1)
    for target in PCA_VARIANCE_TARGETS
}

scree_table = pd.DataFrame(
    {
        "varianza objetivo": list(scree_component_counts),
        "componentes en el train del fold ilustrativo": list(scree_component_counts.values()),
    }
)
display(scree_table)
print("El scree plot es descriptivo; la dimensión usada por cada propuesta se estima de nuevo dentro de cada fold.")

fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
component_axis = np.arange(1, cumulative_explained_variance.size + 1)
ax.plot(component_axis, cumulative_explained_variance, color="#2878B5", linewidth=2.5)
ax.fill_between(component_axis, cumulative_explained_variance, color="#2878B5", alpha=0.12)
ax.set(
    title="PCA en el train del primer fold · varianza explicada acumulada",
    xlabel="Número de componentes principales",
    ylabel="Fracción de varianza explicada",
    ylim=(0, 1.06),
    xlim=(1, cumulative_explained_variance.size),
)
ax.grid(color="#CBD5E1", alpha=0.55)

annotation_offsets = {
    0.80: (16, -26),
    0.90: (16, -22),
    0.95: (16, 12),
}
for target, component_count in scree_component_counts.items():
    ax.axhline(target, linestyle="--", linewidth=1.15, color="#64748B", alpha=0.65)
    ax.axvline(component_count, linestyle=":", linewidth=1.15, color="#64748B", alpha=0.55)
    ax.scatter([component_count], [target], color="#D90429", s=45, zorder=5)
    dx, dy = annotation_offsets[target]
    ax.annotate(
        f"{target:.0%}: {component_count} componentes",
        xy=(component_count, target),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=9.5,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.92},
        arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.8},
    )

fig.savefig(PLOTS_DIR / "pca_scree_pair2.png", bbox_inches="tight")
plt.show()

# ## 7. Pareja 2: grid PCA + KNN, diferencias pareadas y selección
#
# Se recorren las 12 combinaciones `varianza objetivo × k`. Se conserva todo lo demás igual a la base: distancia euclidiana (`Minkowski p=2`), voto uniforme y búsqueda `brute`. `svd_solver="full"` hace determinista la descomposición; PCA no necesita semilla aleatoria en esta configuración. `whiten=False` preserva escalas relativas.
#
# Por cada `(varianza objetivo, k, fold)` se registran F1 macro y exactitud de train/validación, `pca.n_components_` real, tamaños y cinco tiempos de predicción más la mediana. `n_components_` puede variar entre folds aunque el umbral de varianza sea fijo; por eso no se sustituye por una dimensión supuesta.
#
# Para cada configuración, la diferencia se empareja con la línea base del **mismo `fold_id` y `k`**: `Delta F1 = F1 propuesta - F1 base` y análogamente para exactitud. Se resume la distribución de las 15 diferencias con media y DE muestral. No se reportan pruebas estadísticas ni valores p.
#
# Regla para elegir la propuesta: (1) encontrar el máximo F1 macro medio en validación; (2) retener candidatas a no más de `Delta=0.005`; (3) menor dimensión media real entre folds; (4) menor DE de F1; (5) menor `k`. Si todavía hay empate exacto, se usa el umbral menor como desempate determinista documentado. La prueba reservada no interviene.

# In[15]:


pca_fold_rows = []
for fold_number, ((train_positions, validation_positions), fold_info) in enumerate(
    zip(cv_splits, fold_records), start=1
):
    X_train_fold = X_development[train_positions]
    y_train_fold = y_development[train_positions]
    X_validation_fold = X_development[validation_positions]
    y_validation_fold = y_development[validation_positions]

    for variance_target in PCA_VARIANCE_TARGETS:
        for k in K_VALUES:
            # PCA y KNN viven en el mismo Pipeline para evitar ajustar PCA fuera del train fold.
            model = Pipeline(
                [
                    ("pca", PCA(n_components=variance_target, whiten=False, svd_solver="full")),
                    (
                        "knn",
                        KNeighborsClassifier(
                            n_neighbors=k,
                            metric="minkowski",
                            p=2,
                            weights="uniform",
                            algorithm="brute",
                        ),
                    ),
                ]
            )
            model.fit(X_train_fold, y_train_fold)
            train_predictions = model.predict(X_train_fold)
            validation_predictions = model.predict(X_validation_fold)
            timing_measurements_ms = measure_prediction_time_ms(model, X_validation_fold)

            pca_fold_rows.append(
                {
                    "fold_id": fold_info["fold_id"],
                    "repetition": fold_info["repetition"],
                    "fold_in_repetition": fold_info["fold_in_repetition"],
                    "family": "PCA+KNN",
                    "variance_target": variance_target,
                    "k": k,
                    "n_features_original": X_train_fold.shape[1],
                    "n_components_retained": int(model.named_steps["pca"].n_components_),
                    "n_train": y_train_fold.size,
                    "n_validation": y_validation_fold.size,
                    "f1_macro_train": f1_score(y_train_fold, train_predictions, average="macro", zero_division=0),
                    "accuracy_train": accuracy_score(y_train_fold, train_predictions),
                    "f1_macro_validation": f1_score(
                        y_validation_fold, validation_predictions, average="macro", zero_division=0
                    ),
                    "accuracy_validation": accuracy_score(y_validation_fold, validation_predictions),
                    "prediction_ms_median": float(np.median(timing_measurements_ms)),
                    **{
                        f"prediction_ms_measurement_{measurement_number}": timing
                        for measurement_number, timing in enumerate(timing_measurements_ms, start=1)
                    },
                }
            )

pca_fold_metrics = pd.DataFrame(pca_fold_rows)
expected_pca_evaluations = N_SPLITS * N_REPEATS * len(PCA_VARIANCE_TARGETS) * len(K_VALUES)
if len(pca_fold_metrics) != expected_pca_evaluations:
    raise AssertionError(f"Se esperaban {expected_pca_evaluations} evaluaciones PCA; se obtuvieron {len(pca_fold_metrics)}.")
if pca_fold_metrics["n_components_retained"].isna().any():
    raise AssertionError("Falta la dimensión PCA real de al menos un fold.")

PCA_FOLD_METRICS_PATH = PAIR2_RESULTS_DIR / "pca_fold_metrics.csv"
pca_fold_metrics.to_csv(PCA_FOLD_METRICS_PATH, index=False)

summary_metrics = (
    "f1_macro_train",
    "accuracy_train",
    "f1_macro_validation",
    "accuracy_validation",
    "n_components_retained",
    "prediction_ms_median",
)
pca_summary = (
    pca_fold_metrics.groupby(["variance_target", "k"], sort=True)[list(summary_metrics)]
    .agg(["mean", "std"])
)
pca_summary.columns = [f"{metric}_{statistic}" for metric, statistic in pca_summary.columns]
pca_summary = pca_summary.reset_index()

# Diferencias pareadas: una propuesta a la vez frente a la base del mismo k y los mismos 15 folds.
paired_difference_rows = []
for (variance_target, k), proposal_group in pca_fold_metrics.groupby(["variance_target", "k"], sort=True):
    baseline_group = fold_metrics.loc[fold_metrics["k"].eq(k)]
    fold_differences, _ = paired_difference_summary(proposal_group, baseline_group)
    fold_differences.insert(1, "variance_target", variance_target)
    paired_difference_rows.extend(fold_differences.to_dict(orient="records"))

pca_paired_differences = pd.DataFrame(paired_difference_rows)
PCA_PAIRED_PATH = PAIR2_RESULTS_DIR / "pca_paired_differences_by_fold.csv"
pca_paired_differences.to_csv(PCA_PAIRED_PATH, index=False)
pca_paired_summary = (
    pca_paired_differences.groupby(["variance_target", "k"], sort=True)[
        ["delta_f1_macro_validation", "delta_accuracy_validation"]
    ]
    .agg(["mean", "std"])
)
pca_paired_summary.columns = [f"{metric}_{statistic}" for metric, statistic in pca_paired_summary.columns]
pca_paired_summary = pca_paired_summary.reset_index()
PCA_PAIRED_SUMMARY_PATH = PAIR2_RESULTS_DIR / "pca_paired_difference_summary.csv"
pca_paired_summary.to_csv(PCA_PAIRED_SUMMARY_PATH, index=False)

# Selección descriptiva por F1 medio, margen, dimensión real media, DE y k.
max_pca_validation_f1 = pca_summary["f1_macro_validation_mean"].max()
pca_candidates = pca_summary.loc[
    max_pca_validation_f1 - pca_summary["f1_macro_validation_mean"] <= SELECTION_TOLERANCE
].copy()
pca_candidates = pca_candidates.sort_values(
    ["n_components_retained_mean", "f1_macro_validation_std", "k", "variance_target"],
    ascending=True,
    kind="stable",
)
selected_proposal = pca_candidates.iloc[0]
selected_paired_row = pca_paired_summary.loc[
    pca_paired_summary["variance_target"].eq(selected_proposal["variance_target"])
    & pca_paired_summary["k"].eq(selected_proposal["k"])
].iloc[0]

candidates_records = [
    {
        "variance_target": float(row["variance_target"]),
        "k": int(row["k"]),
        "mean_retained_components": float(row["n_components_retained_mean"]),
        "f1_macro_validation_mean": float(row["f1_macro_validation_mean"]),
        "f1_macro_validation_std": float(row["f1_macro_validation_std"]),
    }
    for _, row in pca_candidates.iterrows()
]

PCA_SUMMARY_PATH = PAIR2_RESULTS_DIR / "pca_summary.csv"
PCA_SELECTION_PATH = PAIR2_RESULTS_DIR / "selected_proposal.json"
pca_summary.to_csv(PCA_SUMMARY_PATH, index=False)
PCA_SELECTION_PATH.write_text(
    json.dumps(
        {
            "selected_family": "PCA+KNN",
            "selected_variance_target": float(selected_proposal["variance_target"]),
            "selected_k": int(selected_proposal["k"]),
            "mean_retained_components": float(selected_proposal["n_components_retained_mean"]),
            "mean_validation_macro_f1": float(selected_proposal["f1_macro_validation_mean"]),
            "std_validation_macro_f1": float(selected_proposal["f1_macro_validation_std"]),
            "paired_delta_f1_validation_mean": float(selected_paired_row["delta_f1_macro_validation_mean"]),
            "paired_delta_f1_validation_std": float(selected_paired_row["delta_f1_macro_validation_std"]),
            "paired_delta_accuracy_validation_mean": float(selected_paired_row["delta_accuracy_validation_mean"]),
            "paired_delta_accuracy_validation_std": float(selected_paired_row["delta_accuracy_validation_std"]),
            "selection_tolerance": SELECTION_TOLERANCE,
            "candidates_within_tolerance": candidates_records,
            "tie_breaking": [
                "lower mean number of components retained across folds",
                "lower sample SD of validation macro F1",
                "lower k",
                "lower variance target for an exact remaining tie",
            ],
            "test_used_for_selection": False,
        },
        indent=2,
    ),
    encoding="utf-8",
)

# Tabla comparativa unificada (§4.2 y §8.3 del README) combinando métricas y diferencias pareadas.
pca_merged = pca_summary.merge(pca_paired_summary, on=["variance_target", "k"], validate="one_to_one")
pca_comparative_table = pd.DataFrame(
    {
        "Configuración": pca_merged.apply(
            lambda row: f"PCA {row['variance_target']:.0%} + KNN (k={int(row['k'])})", axis=1
        ),
        "F1 macro train (media ± DE)": pca_merged.apply(
            lambda row: f"{row['f1_macro_train_mean']:.4f} ± {row['f1_macro_train_std']:.4f}", axis=1
        ),
        "F1 macro val (media ± DE)": pca_merged.apply(
            lambda row: f"{row['f1_macro_validation_mean']:.4f} ± {row['f1_macro_validation_std']:.4f}", axis=1
        ),
        "Exactitud train (media ± DE)": pca_merged.apply(
            lambda row: f"{row['accuracy_train_mean']:.4f} ± {row['accuracy_train_std']:.4f}", axis=1
        ),
        "Exactitud val (media ± DE)": pca_merged.apply(
            lambda row: f"{row['accuracy_validation_mean']:.4f} ± {row['accuracy_validation_std']:.4f}", axis=1
        ),
        "D_pca (media ± DE)": pca_merged.apply(
            lambda row: f"{row['n_components_retained_mean']:.2f} ± {row['n_components_retained_std']:.2f}", axis=1
        ),
        "Tiempo pred. val ms (media ± DE)": pca_merged.apply(
            lambda row: f"{row['prediction_ms_median_mean']:.4f} ± {row['prediction_ms_median_std']:.4f}", axis=1
        ),
        "Δ F1 val vs base (media ± DE)": pca_merged.apply(
            lambda row: f"{row['delta_f1_macro_validation_mean']:+.4f} ± {row['delta_f1_macro_validation_std']:.4f}",
            axis=1,
        ),
        "Δ Exactitud val vs base (media ± DE)": pca_merged.apply(
            lambda row: f"{row['delta_accuracy_validation_mean']:+.4f} ± {row['delta_accuracy_validation_std']:.4f}",
            axis=1,
        ),
    }
)
PCA_COMPARATIVE_PATH = PAIR2_RESULTS_DIR / "pca_comparative_table.csv"
pca_comparative_table.to_csv(PCA_COMPARATIVE_PATH, index=False)

print("Tabla comparativa unificada de las 12 propuestas PCA + KNN (§8.3):")
display(pca_comparative_table)

print(f"\nCandidatas dentro de Δ ≤ {SELECTION_TOLERANCE} del máximo F1 ({max_pca_validation_f1:.4f}), ordenadas por desempate:")
display(
    pca_candidates[
        ["variance_target", "k", "n_components_retained_mean", "f1_macro_validation_mean", "f1_macro_validation_std"]
    ].style.format(
        {
            "variance_target": "{:.0%}",
            "n_components_retained_mean": "{:.2f}",
            "f1_macro_validation_mean": "{:.4f}",
            "f1_macro_validation_std": "{:.4f}",
        }
    )
)

print(f"Evaluaciones PCA+KNN: {len(pca_fold_metrics)} (= 12 configuraciones × 15 folds)")
print(f"Dimensiones retenidas observadas: {sorted(pca_fold_metrics['n_components_retained'].unique().tolist())}")
print(
    f"Propuesta seleccionada: varianza={selected_proposal['variance_target']:.0%}, "
    f"k={int(selected_proposal['k'])}, D medio={selected_proposal['n_components_retained_mean']:.2f}, "
    f"F1 macro validación={selected_proposal['f1_macro_validation_mean']:.4f} ± "
    f"{selected_proposal['f1_macro_validation_std']:.4f}, "
    f"Δ F1 vs base={selected_paired_row['delta_f1_macro_validation_mean']:+.4f} ± "
    f"{selected_paired_row['delta_f1_macro_validation_std']:.4f}."
)
print(f"Filas por fold: {PCA_FOLD_METRICS_PATH}")
print(f"Tabla comparativa unificada: {PCA_COMPARATIVE_PATH}")
print(f"Resumen y selección: {PCA_SUMMARY_PATH}; {PCA_SELECTION_PATH}")
print(f"Diferencias pareadas: {PCA_PAIRED_PATH}; {PCA_PAIRED_SUMMARY_PATH}")

# ## 8. Comparación visual de las propuestas PCA
#
# En el gráfico de la izquierda, cada punto representa una configuración PCA+KNN: el eje horizontal muestra el número medio real de componentes retenidos y el vertical el F1 macro medio de validación. Barras horizontales y verticales representan ±1 DE entre folds. Color identifica el umbral de varianza; marcador distingue `k`. La estrella compara la base seleccionada (64 atributos) y la propuesta seleccionada. El gráfico de la derecha relaciona tiempo de predicción y F1; el tiempo es la media ± DE de las medianas por fold. Estas gráficas son descriptivas: no son intervalos de confianza ni evidencia inferencial.

# In[17]:


variance_palette = dict(
    zip(PCA_VARIANCE_TARGETS, sns.color_palette("viridis", n_colors=len(PCA_VARIANCE_TARGETS)))
)
k_markers = {1: "o", 3: "s", 5: "D", 7: "^"}
# Desplazamiento horizontal mínimo en el eje D para evitar solapamiento visual entre valores de k.
k_x_offsets = {1: -0.45, 3: -0.15, 5: 0.15, 7: 0.45}

fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), constrained_layout=True)

for ax, x_mean_metric, x_std_metric, xlabel, title, use_x_offset in (
    (
        axes[0],
        "n_components_retained_mean",
        "n_components_retained_std",
        "Número medio de componentes retenidos (desplazado por k para claridad)",
        "Compresión y F1 macro de validación",
        True,
    ),
    (
        axes[1],
        "prediction_ms_median_mean",
        "prediction_ms_median_std",
        "Tiempo medio de predicción por fold (ms)",
        "Tiempo y F1 macro de validación",
        False,
    ),
):
    for variance_target in PCA_VARIANCE_TARGETS:
        subset = pca_summary.loc[pca_summary["variance_target"].eq(variance_target)]
        for _, row in subset.iterrows():
            k_val = int(row["k"])
            x_val = row[x_mean_metric] + (k_x_offsets[k_val] if use_x_offset else 0.0)
            ax.errorbar(
                x_val,
                row["f1_macro_validation_mean"],
                xerr=row[x_std_metric],
                yerr=row["f1_macro_validation_std"],
                fmt=k_markers[k_val],
                color=variance_palette[variance_target],
                markersize=8,
                capsize=3,
                alpha=0.86,
            )
    ax.set(title=title, xlabel=xlabel, ylabel="F1 macro medio en validación")
    ax.grid(alpha=0.25)

base_selected = base_summary.loc[base_summary["k"].eq(int(selected_base["k"]))].iloc[0]
axes[0].errorbar(
    int(base_selected["n_features"]),
    base_selected["f1_macro_validation_mean"],
    yerr=base_selected["f1_macro_validation_std"],
    fmt="*",
    color="#E76F51",
    markeredgecolor="#263238",
    markeredgewidth=0.7,
    markersize=17,
    capsize=4,
    zorder=5,
)
axes[1].errorbar(
    base_selected["prediction_ms_median_mean"],
    base_selected["f1_macro_validation_mean"],
    xerr=base_selected["prediction_ms_median_std"],
    yerr=base_selected["f1_macro_validation_std"],
    fmt="*",
    color="#E76F51",
    markeredgecolor="#263238",
    markeredgewidth=0.7,
    markersize=17,
    capsize=4,
    zorder=5,
)

selected_k_prop = int(selected_proposal["k"])
selected_x = float(selected_proposal["n_components_retained_mean"]) + k_x_offsets[selected_k_prop]
selected_y = float(selected_proposal["f1_macro_validation_mean"])
selected_time = float(selected_proposal["prediction_ms_median_mean"])
axes[0].scatter(
    [selected_x], [selected_y],
    marker="*", s=260, color="#D90429", edgecolor="white", linewidth=0.9, zorder=6
)
axes[1].scatter(
    [selected_time], [selected_y],
    marker="*", s=260, color="#D90429", edgecolor="white", linewidth=0.9, zorder=6
)

legend_handles = [
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=variance_palette[target], markersize=8, label=f"Varianza {target:.0%}")
    for target in PCA_VARIANCE_TARGETS
]
legend_handles.extend(
    plt.Line2D([0], [0], marker=marker, color="#555555", linestyle="None", markersize=7, label=f"k={k}")
    for k, marker in k_markers.items()
)
legend_handles.extend(
    [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#E76F51", markeredgecolor="#263238", markersize=13, label="KNN base seleccionada"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#D90429", markeredgecolor="white", markersize=13, label="PCA+KNN seleccionada"),
    ]
)
for ax in axes:
    ax.legend(handles=legend_handles, frameon=False, fontsize=8, ncol=2)
fig.suptitle("PCA + KNN · resumen descriptivo de validación cruzada", fontsize=15, fontweight="bold")
fig.savefig(PLOTS_DIR / "pca_knn_tradeoff_cv.png", bbox_inches="tight")
plt.show()

# Gráfico adicional para Slide 12: F1 macro en validación frente a varianza retenida por k.
fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
k_palette = dict(zip(K_VALUES, sns.color_palette("colorblind", n_colors=len(K_VALUES))))
var_x_offsets = {1: -0.0045, 3: -0.0015, 5: 0.0015, 7: 0.0045}

for k_val in K_VALUES:
    subset = pca_summary.loc[pca_summary["k"].eq(k_val)].sort_values("variance_target")
    x_coords = subset["variance_target"].to_numpy() + var_x_offsets[k_val]
    ax.errorbar(
        x_coords,
        subset["f1_macro_validation_mean"].to_numpy(),
        yerr=subset["f1_macro_validation_std"].to_numpy(),
        fmt=f"{k_markers[k_val]}-",
        color=k_palette[k_val],
        linewidth=1.8,
        markersize=7,
        capsize=4,
        alpha=0.9,
        label=f"PCA + KNN (k={k_val})",
    )

base_f1_mean = float(base_selected["f1_macro_validation_mean"])
ax.axhline(
    base_f1_mean,
    linestyle="--",
    linewidth=1.5,
    color="#E76F51",
    label=f"Referencia Base seleccionada (k={int(selected_base['k'])}, F1={base_f1_mean:.4f})",
)
ax.scatter(
    [float(selected_proposal["variance_target"]) + var_x_offsets[selected_k_prop]],
    [selected_y],
    marker="*",
    s=280,
    color="#D90429",
    edgecolor="white",
    linewidth=0.9,
    zorder=6,
    label=f"Propuesta seleccionada ({selected_proposal['variance_target']:.0%}, k={selected_k_prop})",
)

ax.set_xticks(list(PCA_VARIANCE_TARGETS))
ax.set_xticklabels([f"{v:.0%}\n(D={int(pca_summary.loc[pca_summary['variance_target'].eq(v), 'n_components_retained_mean'].iloc[0])})" for v in PCA_VARIANCE_TARGETS])
ax.set(
    title="PCA + KNN · F1 macro en validación según varianza conservada",
    xlabel="Varianza objetivo conservada por PCA",
    ylabel="F1 macro en validación (media ± DE)",
)
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.savefig(PLOTS_DIR / "pca_f1_vs_varianza_cv.png", bbox_inches="tight")
plt.show()

print("Gráficas de pareja 2 guardadas:")
for plot_path in (
    PLOTS_DIR / "pca_scree_pair2.png",
    PLOTS_DIR / "pca_knn_tradeoff_cv.png",
    PLOTS_DIR / "pca_f1_vs_varianza_cv.png",
):
    print(f"- {plot_path.relative_to(PROJECT_DIR)} ({plot_path.stat().st_size:,} bytes)")

# ## 9. Interpretación integrada y entrega para pareja 3
#
# ### Lectura de resultados y límites
#
# Las tablas reportan medias ± DE muestral de las evaluaciones de validación; la DE describe variabilidad entre folds, no significancia. La diferencia pareada compara cada variante PCA con la base del mismo `k` y fold. La configuración seleccionada por validación puede tener una media optimista porque participó en la selección. La prueba reservada aporta la comprobación final y **no se ha evaluado en este notebook**.
#
# La selección base se hace solo dentro de la familia base; la selección de propuesta solo dentro de PCA+KNN. En ambos casos se usa el margen `Delta≤0.005` según README; para PCA, la dimensión es el promedio de `n_components_` real a través de los 15 folds (en este experimento resultó constante en los 15 folds: `13` para 80 %, `21` para 90 % y `28` para 95 %, con DE = `0.0`). Los resultados son descriptivos: no se aplican pruebas estadísticas ni se afirman equivalencia o superioridad general.
#
# ### Archivos persistidos
#
# - `results/pareja_1/indices.json`: split 80/20 y posiciones e índices originales de los 15 folds; es el contrato compartido para todas las parejas.
# - `results/pareja_1/base_fold_metrics.csv`, `base_summary.csv` y `selected_base.json`: línea base, métricas y selección.
# - `results/pareja_2/pca_fold_metrics.csv`: 180 filas (12 configuraciones × 15 folds), train/validación, dimensión real por fold y tiempos.
# - `results/pareja_2/pca_summary.csv`, `pca_comparative_table.csv` y `selected_proposal.json`: medias ± DE, tabla comparativa unificada (§8.3) y selección PCA+KNN con trazabilidad de candidatas.
# - `results/pareja_2/pca_paired_differences_by_fold.csv` y `pca_paired_difference_summary.csv`: diferencias propuesta − base, fold a fold, y resumen descriptivo.
# - `report/plots/`: figuras de distribución, protocolo, KNN base, scree PCA (`pca_scree_pair2.png`), F1 vs. varianza (`pca_f1_vs_varianza_cv.png`) y compromiso dimensiones/tiempo/F1 (`pca_knn_tradeoff_cv.png`).
#
# ### Lo que sigue para pareja 3
#
# 1. Leer `indices.json`, `selected_base.json` y `selected_proposal.json`; usar los índices originales de desarrollo y prueba ya guardados.
# 2. Reentrenar la mejor configuración base y la propuesta con todo desarrollo (80 %). Para PCA, ajustar el pipeline completo con el umbral seleccionado solo sobre desarrollo.
# 3. Evaluar ambos modelos en el 20 % de prueba **una sola vez**. Reportar métricas puntuales, dimensiones, matrices de confusión y tiempos; no añadir DE a una evaluación única.
# 4. No ajustar, reseleccionar ni cambiar parámetros después de consultar el test. Las medias de validación pueden ser optimistas porque participaron en selección.
#
# **Parámetros fijados/no explorados:** no se optimizaron la escala, semilla, partición, folds, métrica euclidiana, voto `weights="distance"` ni `algorithm="kd_tree"`; se mantuvieron constantes para comparar familias bajo el protocolo acordado.
#
# ### Advertencia obligatoria para el informe/presentación
#
# > «Este análisis es meramente descriptivo y no cuenta con apoyo inferencial. Las medias y desviaciones estándar resumen las evaluaciones realizadas; no demuestran diferencias estadísticamente significativas, equivalencia ni superioridad general».
