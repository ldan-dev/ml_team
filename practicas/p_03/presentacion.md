# Guion completo de la presentación — Proyecto 1A

Basado en las 10 secciones obligatorias del PDF (página 9) y las restricciones de la página 10. La regla es: **la diapositiva muestra evidencia; tu voz construye el argumento**. Si algo se puede decir, no se escribe.

> ⚠️ **Nota de estilo:** el notebook de Pareja 1 usa light mode (`seaborn-v0_8-whitegrid`). **Recomiendo que toda la presentación sea light mode** para que los gráficos y las diapositivas se vean como una sola pieza. Si prefieren dark mode, tendrán que regenerar los PNG del notebook.

---

> **Entrega individual obligatoria:** aunque la presentación se prepare en equipo, **cada estudiante debe subir su propia evidencia** en el apartado indicado por el profesor. No asuman que subir un único archivo grupal cubre a todos. Incluyan la autoría completa y confirmen individualmente que cada integrante realizó su entrega.

## 1. Vista general: 20 diapositivas, 6 presentadores

La secuencia sigue las diez secciones requeridas por el PDF. La columna final indica qué criterio de la rúbrica respalda cada bloque.

| # | Sección PDF | Presenta | Tiempo sugerido | Qué va en pantalla | Rúbrica |
|---|---|---|---|---|---|
| 1 | Título y autoría | P1a | 15 s | Título + nombres de las 6 personas + proyecto/variante | Comunicación |
| 2 | Introducción y problema | P1a | 2:00 | Relevancia, limitación de KNN base y pregunta | Problema y datos |
| 3 | Objetivos y fundamento | P1a | 1:30 | Objetivo + ejemplo aplicado de PCA en un dígito | Problema; propuesta |
| 4 | Datos | P1b | 1:30 | Tabla descriptiva + imágenes + fuente | Problema y datos |
| 5 | Datos y preparación | P1b | 1:30 | `X/16`, conteos de clase y split 80/20 | Problema; diseño |
| 6 | Metodología — Base | P2a | 1:30 | KNN, distancia y voto con esquema | Propuesta |
| 7 | Metodología — Propuesta | P2a | 1:30 | PCA+KNN, ejemplo y condiciones de fallo | Propuesta |
| 8 | Metodología — Flujo | P2a | 1:00 | Pipeline y `flujo_validacion.png` | Propuesta; diseño |
| 9 | Diseño experimental (1) | P2b | 1:30 | 5×3 CV, semillas 42/43/44, folds compartidos | Diseño |
| 10 | Diseño experimental (2) | P2b | 1:30 | Métricas, anti-leakage y regla Δ≤0.005 | Diseño |
| 11 | Resultados — Tabla | P3a | 2:00 | Tabla comparativa con medias ± DE y diferencias pareadas | Resultados |
| 12 | Resultados — Gráficos | P3a | 1:30 | KNN base y PCA+KNN; barras = ±1 DE | Resultados |
| 13 | Selección | P3a | 1:00 | Base vs propuesta y justificación por regla | Resultados |
| 14 | Evaluación en test | P3b | 1:30 | Métricas puntuales, sin DE; evaluación única | Resultados |
| 15 | Matrices de confusión | P3b | 1:00 | Heatmaps en test con escala común | Resultados |
| 16 | Tiempos | P3b | 1:00 | Comparación bajo mismo protocolo de medición | Resultados |
| 17 | Discusión | P1a | 1:30 | Evidencia, causas posibles y compromiso F1/tiempo/dimensión | Resultados |
| 18 | Limitaciones + advertencia | P1a | 1:00 | Límites del dataset/protocolo y texto obligatorio | Resultados; comunicación |
| 19 | Conclusiones y trabajo futuro | P1a | 1:00 | Respuesta al objetivo, alcance y continuación | Resultados; comunicación |
| 20 | Referencias | P1a | 15 s | Fuentes del dataset, algoritmos y curso | Comunicación |

**Duración de referencia: 25 min 30 s de exposición**, sin contar preguntas. Confirmen el límite de tiempo asignado; si es menor, recorten primero el guion oral y mantengan en pantalla la evidencia que sustenta cada criterio. El PDF no fija una duración.

### Cobertura de la rúbrica (35 puntos)

| Criterio | Puntos | Diapositivas y evidencia que deben cubrirlo |
|---|---:|---|
| Comprensión del problema y los datos | 6 | 2–5: problema, objetivo, límite de KNN, fuente, atributos, clases y preparación |
| Propuesta de solución y justificación | 9 | 3, 6–8: base vs PCA, papel no supervisado, ejemplo y cuándo puede fallar |
| Diseño experimental y decisiones metodológicas | 7 | 5, 8–10: split, semillas/folds, métricas justificadas, comparación justa y prevención de fuga |
| Resultados, análisis y conclusiones | 8 | 11–19: medias ± DE, selección, prueba, matrices, tiempos, limitaciones y respuesta al objetivo |
| Comunicación y dominio durante la exposición | 5 | Todas: legibilidad, hilo lógico, fuentes, participación equilibrada y respuestas propias |

**Responsabilidad individual:** asignen a cada estudiante diapositivas concretas para explicar, pero aseguren que todos puedan defender también el protocolo, la selección y la conclusión. Cada persona debe subir individualmente la evidencia solicitada por el profesor, incluso si el contenido del archivo es el mismo que el del equipo.

---

## 2. Diapositiva por diapositiva: qué se ve y qué se dice

### Slide 1 — Título y autoría

**EN LA DIAPOSITIVA**
- Título: *"¿Puede PCA comprimir dígitos manuscritos sin perder lo que los distingue? Un estudio descriptivo de PCA + KNN sobre Digits"*
- Proyecto 1 · Variante A
- Nombres de los 6 integrantes (orden de presentación)
- Fecha y curso

**QUÉ DECIR (15 s, P1a):**
> "Buenos días. Somos [nombres], y les presentamos el Proyecto 1, Variante A: usamos PCA para apoyar KNN en el dataset Digits. La pregunta que guía todo el trabajo es si una representación más compacta puede conservar la capacidad de distinguir un dígito de otro, y al mismo tiempo reducir el costo de predicción."

**NO escribir en la diapositiva:** la pregunta completa (va en la slide 2), la metodología, ni los nombres de las técnicas en detalle.

---

### Slide 2 — Introducción y planteamiento del problema

**EN LA DIAPOSITIVA**
- **Gancho visual:** una imagen 8×8 de un "7" y tres variantes distintas del mismo dígito escritas a mano (si no tienen tres, usen tres imágenes del dataset del mismo dígito).
- **Tres bullets cortos:**
  - Reconocer un dígito escrito a mano no es trivial: la misma persona lo escribe distinto cada vez.
  - Con 64 píxeles por imagen, KNN compara 64 números para decidir.
  - **Pregunta:** ¿podemos comprimir esa representación sin perder lo que distingue a un dígito de otro?
- Imagen pequeña del logo de MyScript/Nebo o similar (opcional, para el gancho de la pluma digital).

**QUÉ DECIR (2 min, P1a):**
> "Antes de empezar, una pregunta: ¿alguien acá usó una tablet con lápiz para tomar notas o llenar formularios? ¿Les reconoció bien los números? ¿Tuvieron que borrar un '7' o un '4' porque la máquina lo confundió?"
>
> *(pausa breve para que levanten la mano o asientan)*
>
> "Ese problema —que un '1' con base y un '1' sin base sean el mismo dígito para nosotros, pero vectores distintos para una máquina— es el que estudiamos acá. Herramientas como Nebo o MyScript existen justamente porque esa tarea sigue siendo un problema de investigación activo. Nuestro trabajo aborda una versión mucho más controlada de ese problema: imágenes de 8×8 píxeles del dataset Digits."
>
> "Cada imagen se convierte en un vector de 64 números. KNN, nuestro clasificador base, compara esos 64 números contra cada ejemplo de entrenamiento para decidir la clase. La pregunta es: **¿podemos reducir esos 64 a muchos menos, sin perder la capacidad de distinguir un dígito de otro?** Esa es la pregunta de investigación de este proyecto."

**Lo que NO se dice:** "Esto es importante para la industria" (genérico), "la inteligencia artificial ha revolucionado" (relleno), historia del ML.

---

### Slide 3 — Objetivos y fundamento (con ejemplo sencillo)

**EN LA DIAPOSITIVA**
- **Objetivo general (1 frase):** *Determinar si PCA reduce la dimensión y el costo de predicción de KNN conservando su F1 macro en Digits.*
- **Ejemplo visual (3 pasos):**
  - `Imagen 8×8` → `64 números` → `~D componentes` → `KNN`
- Nota al pie: *"D es el número real retenido por PCA en cada fold; el ejemplo es ilustrativo."*

**QUÉ DECIR (1:30 min, P1a):**
> "Nuestro objetivo es concreto: determinar si PCA reduce la dimensión y el costo de predicción de KNN, conservando su F1 macro. No asumimos que PCA mejora; evaluamos si conserva o no el rendimiento."
>
> "La idea es simple. Una imagen de 8×8 son 64 números. PCA encuentra direcciones que concentran la mayor varianza de esos datos, y podemos quedarnos solo con las primeras. KNN entonces busca vecinos en ese espacio reducido. El ejemplo de la diapositiva muestra ~20 componentes, pero ese número es **ilustrativo**: el D real lo obtiene PCA en cada fold, y lo vamos a reportar."
>
> "El mecanismo esperado de mejora es doble: menos dimensiones significan comparaciones más rápidas, y PCA puede descartar píxeles de fondo que son ruido. Pero también hay un riesgo: si los detalles descartados eran los que distinguían un 3 de un 8, el rendimiento cae. Eso es lo que medimos."

**Lo que NO se dice:** "PCA es maravilloso" (sesgo), eigenvectores y covarianza (va en la slide 7), "esto demuestra que..." (aún no hay resultados).

---

### Slide 4 — Datos

**EN LA DIAPOSITIVA**
- **Tabla pequeña:**

| Dato | Valor |
|---|---|
| Instancias | 1,797 |
| Características | 64 (8×8) |
| Clases | 10 (0–9) |
| Variable objetivo | Dígito (`y`, clases 0–9) |
| Rango de píxeles | 0–16 |
| Escritores en el conjunto de origen | 43 (referencia de la fuente; nuestro split no es por escritor) |
| Creadores | Alpaydin & Kaynak, 1998 |

- **Cuadrícula de imágenes** (`digits_ejemplos.png` generada por Pareja 1).
- **Bar chart de distribución de clases** (opcional, si cabe; si no, va en backup).
- **Frase de origen (1 línea):** *"NIST (formularios de papel) → subconjunto de prueba → 32×32 reducido a 8×8 contando píxeles en bloques 4×4."*

**QUÉ DECIR (1:30 min, P1b):**
> "Digits no se inventó para scikit-learn. La fuente describe imágenes manuscritas digitalizadas y reducidas a 8×8. Aunque el conjunto original se atribuye a 43 escritores, nuestra partición 80/20 es aleatoria y estratificada, no separa por escritor. Por eso no afirmamos que el test represente escritores no vistos."
>
> "Las imágenes originales eran de 32×32. Para llegar a 8×8, cada imagen se dividió en bloques de 4×4 y se contó cuántos píxeles estaban encendidos. Cada celda resultante es un entero entre 0 y 16. Es decir, **el dataset ya trae una reducción de dimensionalidad hecha a mano**: de 1,024 píxeles a 64 características."
>
> "Las 10 clases están casi balanceadas: entre 174 y 183 ejemplos por dígito. Por eso F1 macro y exactitud van a estar muy cerca en nuestros resultados, y por eso F1 macro es una elección sensata: pondera igual a las 10 clases."

**Lo que NO se dice:** "MNIST es famoso" (confunde al público), "escala de grises" (visible en las imágenes), "es un dataset pequeño" (no aporta).

---

### Slide 5 — Preparación

**EN LA DIAPOSITIVA**
- **Diagrama de flujo horizontal:**
  ```
  1,797 imágenes → Split estratificado 80/20 → 1,437 desarrollo / 360 prueba
                                              ↓
                                    X / 16 (escala conocida [0, 16])
  ```
- **Dos bullets:**
  - Normalización fija `X / 16`: no se ajusta escalador, el rango es conocido.
  - Split desarrollo/prueba con `random_state = 42`; CV con semillas `42`, `43` y `44` (una por repetición).

**QUÉ DECIR (1:30 min, P1b):**
> "Reservamos una sola vez el 20 % como prueba, con estratificación: 1,437 imágenes para desarrollo y 360 para prueba. La estratificación conserva la proporción de las 10 clases en ambas partes."
>
> "Aplicamos una normalización fija: dividimos cada píxel entre 16, que es el máximo conocido del dataset. No ajustamos un escalador con los datos, porque el rango [0, 16] es una propiedad del dataset, no algo que tengamos que estimar. Esto evita cualquier fuga de información desde validación o prueba."
>
> "El split desarrollo/prueba usa la semilla 42. Para la validación usamos semillas 42, 43 y 44, una distinta por repetición, y guardamos los índices exactos de los 15 folds. Así se reproduce cada partición y todas las configuraciones comparan usando **exactamente los mismos folds**."

**Lo que NO se dice:** "usamos StandardScaler" (no es así), "dividimos entre el máximo observado" (es entre 16, constante conocida).

---

### Slide 6 — Metodología: KNN base

**EN LA DIAPOSITIVA**
- **Diagrama conceptual de KNN:** un punto de consulta y sus 7 vecinos, con votos.
- **Parámetros (tabla pequeña):**

| Parámetro | Valor |
|---|---|
| Distancia | Euclidiana (`p=2`) |
| Voto | Uniforme |
| Algoritmo | `brute` |
| k explorados | 1, 3, 5, 7 |
| Configuraciones base | 4 |

- **Frase clave:** *"KNN es lazy: no entrena, compara al predecir. Su costo es O(N_train · D)."*

**QUÉ DECIR (1:30 min, P2a):**
> "Nuestro clasificador base es KNN con las 64 características. KNN es un método basado en instancias: para una imagen nueva, busca los k ejemplos de entrenamiento más cercanos y asigna la clase más votada. Usamos distancia euclidiana y voto uniforme, donde cada vecino pesa igual."
>
> "Fijamos `algorithm='brute'` para que las comparaciones de tiempo con la propuesta sean justas: siempre calculamos todas las distancias, sin estructuras de búsqueda acelerada que podrían dar tiempos distintos entre modelos."
>
> "Probamos k = 1, 3, 5 y 7. Son 4 configuraciones base. La clave es que KNN es **lazy**: no construye un modelo, sino que al predecir compara la consulta contra todo el entrenamiento. Su costo es proporcional a N_train × D. Si reducimos D con PCA, el costo debería bajar."

**Lo que NO se dice:** fórmulas de distancia (van en el notebook), "KNN es un algoritmo simple" (trivial).

---

### Slide 7 — Metodología: PCA + KNN (propuesta)

**EN LA DIAPOSITIVA**
- **Pipeline visual:**
  ```
  X (64D) → PCA(whiten=False, varianza q) → Z (D_pca) → KNN (mismos parámetros)
  ```
- **Tabla pequeña:**

| Parámetro | Valor |
|---|---|
| Varianza conservada | 80 %, 90 %, 95 % |
| `whiten` | `False` |
| k explorados | 1, 3, 5, 7 |
| Configuraciones propuestas | 12 |

- **Frase clave:** *"PCA no usa etiquetas. Se ajusta solo con el train del fold; validación se proyecta con `.transform()`."*

**QUÉ DECIR (1:30 min, P2a):**
> "Nuestra propuesta es insertar PCA antes de KNN. PCA es una transformación lineal no supervisada: no usa las etiquetas, solo la estructura de los datos. Encuentra las direcciones que concentran la mayor varianza y proyecta los datos sobre ellas."
>
> "Evaluamos retener el 80, 90 y 95 % de la varianza. Para cada umbral, PCA decide **automáticamente** cuántos componentes conservar. Ese número real, D_pca, lo registramos fold a fold, porque puede cambiar entre folds."
>
> "Un detalle crítico: usamos `whiten=False`. Si blanqueáramos, dividiríamos cada componente por su desviación estándar, y eso cambiaría la escala de las distancias que KNN usa. Al no blanquear, preservamos la magnitud relativa de los componentes, que es lo que KNN necesita."
>
> "Combinamos 3 umbrales de varianza × 4 valores de k = 12 configuraciones propuestas."

**Lo que NO se dice:** "PCA es una técnica de reducción de dimensionalidad" (obvio), eigenvectores (va en backup si preguntan), "mejora la interpretabilidad" (no es el foco de esta variante).

---

### Slide 8 — Metodología: flujo completo (anti-leakage)

**EN LA DIAPOSITIVA**
- **El diagrama `flujo_validacion.png` generado por Pareja 1** (ocupa 80 % de la slide).
- **Título:** *"Diseño experimental: la prueba nunca participa en la selección."*

**QUÉ DECIR (1:00 min, P2a):**
> "Este diagrama resume el flujo completo. La prueba reservada (360 imágenes) queda fuera de todo el proceso de selección. Solo Pareja 3 la toca al final, **una sola vez**, después de integrar las propuestas."
>
> "En desarrollo aplicamos validación cruzada repetida: 5 folds × 3 repeticiones = 15 evaluaciones por configuración. En cada fold, PCA y KNN se ajustan **solo con el train de ese fold**. La validación de ese fold solo se proyecta y se predice, nunca se usa para ajustar."
>
> "Este aislamiento es lo que evita el *data leakage*: si ajustáramos PCA con todos los datos antes del split, la validación contaminaría el modelo y los resultados serían optimistas."

**Lo que NO se dice:** repetir los números de las slides 6 y 7.

---

### Slide 9 — Diseño experimental (1): 5×3 CV y anti-leakage

**EN LA DIAPOSITIVA**
- **Diagrama 5×3:** 3 filas (repeticiones) × 5 columnas (folds), con un check en cada celda que diga "validación".
- **Texto corto:**
  - 15 evaluaciones por configuración.
  - Semillas CV `42`, `43` y `44`, una por repetición; base y propuesta reutilizan exactamente los mismos folds.
  - Mismos folds para todas las configuraciones → comparación justa.
  - **Anti-leakage:** PCA y KNN se ajustan dentro de cada fold.

**QUÉ DECIR (1:30 min, P2b):**
> "El protocolo consiste en tres validaciones `StratifiedKFold` de 5 folds, con semillas 42, 43 y 44, una por repetición. En cada fold se entrena con 4 y se valida con el restante. Al final, cada observación de desarrollo se valida exactamente una vez por repetición, y tenemos 15 resultados por configuración."
>
> "Un punto clave: las 15 mediciones **no son 15 experimentos independientes**. Los folds comparten datos. Lo que sí es cierto es que los 15 resultados nos dan una idea de la variabilidad del modelo frente a distintas particiones."
>
> "Para comparar base y propuesta, usamos **exactamente los mismos folds**. Eso es lo que permite calcular diferencias pareadas fold a fold, en vez de restar medias. La diferencia pareada es más informativa porque controla la variabilidad del fold."
>
> "Y el aislamiento: en cada fold, PCA se ajusta solo con el train de ese fold, KNN se entrena solo con el train, y la validación solo se proyecta y predice."

**Lo que NO se dice:** "esto es estadísticamente robusto" (prohibido), "los resultados son generalizables" (prohibido).

---

### Slide 10 — Diseño experimental (2): regla de selección

**EN LA DIAPOSITIVA**
- **Caja destacada con la regla:**
  ```
  1. Mayor F1 macro medio en validación
  2. Si Δ ≤ 0.005 dentro de una familia:
     → menor dimensión (D_pca)
     → menor DE
     → menor k
  ```
- **Nota al pie:** *"Regla fijada **antes** de ver test. La prueba no participa en la selección."*
- **Métricas:** F1 macro como principal (igual peso para cada dígito); exactitud como complemento.

**QUÉ DECIR (1:30 min, P2b):**
> "La regla de selección se fijó antes de ver resultados de test. Primero, elegimos la configuración con mayor F1 macro medio en validación. Pero como las 15 evaluaciones tienen variabilidad, dos configuraciones pueden estar muy cerca. Para evitar elegir por diferencias que podrían ser ruido, aplicamos una tolerancia: si la diferencia es de 0.005 o menos, desempatamos."
>
> "El primer desempate es **menor dimensión**. Esto es lo que nos interesa en esta variante: si dos configuraciones rinden igual, preferimos la que usa menos componentes, porque el objetivo es comprimir. Si la dimensión también empata, preferimos menor desviación estándar: la configuración más estable entre folds. Y finalmente, menor k."
>
> "Un detalle importante para la familia base: todas las configuraciones base usan las 64 características, así que el desempate por dimensión no aplica. En la base, el orden efectivo es mayor F1 → menor DE → menor k."

**Lo que NO se dice:** "esto garantiza la mejor elección" (no garantiza nada, es una regla práctica), "el margen es estadísticamente significativo" (prohibido).

---

### Slide 11 — Resultados: tabla comparativa

**EN LA DIAPOSITIVA**
- **Tabla resumida con 6-8 filas** (el resto va en backup):

| Configuración | F1 macro val (media ± DE) | F1 macro train | D | Δ F1 vs base (media ± DE) |
|---|---|---|---|---|
| Base k=1 | 0.9868 ± 0.0069 | 1.0000 | 64 | — |
| **Base k=3 (seleccionada)** | 0.9861 ± 0.0064 | 0.9934 | 64 | — |
| Base k=5 | 0.9847 ± 0.0092 | 0.9905 | 64 | — |
| Base k=7 | 0.9819 ± 0.0106 | 0.9884 | 64 | — |
| PCA 80 % k=3 | 0.9776 ± 0.0086 | 0.9897 | 13 | -0.0085 ± 0.0055 |
| **PCA 90 % k=3 (seleccionada)** | 0.9847 ± 0.0070 | 0.9926 | 21 | -0.0014 ± 0.0040 |
| PCA 95 % k=3 | 0.9856 ± 0.0077 | 0.9930 | 28.07 ± 0.26 | -0.0005 ± 0.0037 |

- **Fila de la configuración seleccionada resaltada** (fondo del color de acento).
- **Nota al pie:** *"Las 15 mediciones comparten folds; no son experimentos independientes."*

**QUÉ DECIR (2:00 min, P3a):**
> "Esta tabla resume las configuraciones principales. La columna de F1 macro en validación es nuestra métrica principal. La columna Δ vs base muestra la diferencia pareada fold a fold, no la diferencia de medias."
>
> "Lo primero que notamos: la base seleccionada, KNN con k=3, tiene F1 macro de validación 0.9861 ± 0.0064. Es un desempeño alto en este conjunto; por eso la pregunta práctica es si PCA puede reducir dimensión y tiempo manteniendo resultados cercanos."
>
> "El F1 de PCA al 80 % cae más: para k=3 es 0.9776 ± 0.0086 y usa 13 componentes. Al 90 % con k=3 queda en 0.9847 ± 0.0070 y usa 21; al 95 % queda en 0.9856 ± 0.0077 y usa en promedio 28.07. En general, conservar más varianza acerca el resultado al de la base, a costa de retener más componentes."
>
> "Para la propuesta seleccionada, la diferencia pareada contra la base k=3 es -0.0014 ± 0.0040. La media es ligeramente negativa y la dispersión entre folds es mayor que esa diferencia; es un resumen descriptivo, no una prueba de equivalencia."
>
> "En las diapositivas de respaldo está la tabla completa con las 16 configuraciones y las métricas de entrenamiento, exactitud y tiempos. Aquí seleccionamos lo que sostiene la comparación."

**Lo que NO se dice:** "PCA es significativamente mejor" (prohibido), "la diferencia es estadísticamente..." (prohibido).

---

### Slide 12 — Resultados: gráficos

**EN LA DIAPOSITIVA**
- **Dos gráficos lado a lado:**
  - Izquierda: `knn_base_metricas_cv.png` (F1 macro vs k, base).
  - Derecha: `pca_f1_vs_varianza_cv.png` (F1 macro vs varianza conservada por k).
- **Frase de lectura:** *"Las barras son ±1 DE entre folds, no intervalos de confianza."*

**QUÉ DECIR (1:30 min, P3a):**
> "Este es el panorama visual de la base. Cada punto es la media de 15 folds, y las barras son ±1 desviación estándar entre folds. **No son intervalos de confianza**: son una medida de dispersión descriptiva."
>
> "En la base, k=1 tiene la media de F1 más alta, 0.9868, pero k=3 queda muy cerca con 0.9861 y menor desviación estándar, 0.0064 frente a 0.0069. Por la regla fijada dentro del margen práctico, se selecciona k=3. El F1 disminuye al aumentar k hasta 7, donde la media es 0.9819."
>
> "En PCA, retener más varianza también aumenta la dimensión: aproximadamente 13, 21 y 28 componentes para los umbrales 80 %, 90 % y 95 %. El F1 de validación suele ser mayor con 90 % y 95 % que con 80 %, aunque el resultado también depende de k."
>
> "Lo importante es que esta gráfica es la que nos permite ver si hay un umbral a partir del cual comprimir más empieza a costar rendimiento."

**Lo que NO se dice:** leer cada valor de la gráfica en voz alta (el público lo ve).

---

### Slide 13 — Selección final (base y propuesta)

**EN LA DIAPOSITIVA**
- **Tabla 2 filas:**

| Familia | Config seleccionada | F1 macro val (media ± DE) | D | Justificación |
|---|---|---|---|---|
| Base | KNN k=3 | 0.9861 ± 0.0064 | 64 | Menor DE dentro de Δ≤0.005 |
| Propuesta | PCA 90 % + KNN k=3 | 0.9847 ± 0.0070 | 21 | Δ≤0.005 → menor D |

- **Callout:** *"La media de validación se usó para seleccionar; puede ser optimista. La prueba aporta la comprobación final."*

**QUÉ DECIR (1:00 min, P3a):**
> "Aplicando la regla, la base seleccionada es k = 3, con un F1 macro medio de 0.9861 ± 0.0064."
>
> "Para la propuesta, varias configuraciones quedaron dentro del margen de 0.005. Entre las de menor dimensión media, PCA al 90 % con k = 3 tuvo la menor DE de F1; retuvo en promedio 21 componentes. Su F1 macro medio es 0.9847 ± 0.0070, una diferencia pareada de -0.0014 ± 0.0040 frente a la base de k = 3."
>
> "Un recordatorio importante: esta media de validación se usó **para elegir** la configuración. Eso la vuelve optimista. La prueba reservada, que evaluamos a continuación, es la comprobación final e independiente."

---

### Slide 14 — Evaluación final en test

**EN LA DIAPOSITIVA**
- **Tabla 2×4:**

| Modelo | F1 macro test | Exactitud test | D | Tiempo predicción (mediana, ms) |
|---|---|---|---|---|
| Base (k=3) | 0.9859 | 0.9861 | 64 | 2.205 |
| Propuesta (PCA 90 %, k=3) | 0.9858 | 0.9861 | 21 | 1.391 |

- **Nota al pie (obligatoria):** *"Evaluación única. No se reporta DE."*

**QUÉ DECIR (1:30 min, P3b):**
> "Evaluamos las dos configuraciones seleccionadas sobre el 20 % de prueba reservado. Esta evaluación se hizo **una sola vez**, después de todas las decisiones. Por eso no reportamos desviación estándar: es un solo número."
>
> "El F1 macro en test fue de 0.9859 para la base y 0.9858 para la propuesta: la diferencia propuesta menos base es -0.0001. Ambos modelos acertaron 355 de las 360 imágenes, con exactitud 0.9861."
>
> "Los F1 de test son cercanos a las medias de validación correspondientes: 0.9859 frente a 0.9861 para la base, y 0.9858 frente a 0.9847 para PCA. Esta comparación es descriptiva; no demuestra que la validación estime siempre el resultado futuro."
>
> "La propuesta usa 21 componentes en lugar de 64. En este test obtuvo F1 macro 0.9858 y la misma exactitud que la base. Es evidencia de un resultado cercano en esta partición, no una afirmación de equivalencia general."

**Lo que NO se dice:** "concluimos que PCA es mejor" (si los números no lo dicen), "la diferencia es significativa" (prohibido), agregar DE (prohibido en test).

---

### Slide 15 — Matrices de confusión

**EN LA DIAPOSITIVA**
- **Dos heatmaps lado a lado:**
  - Izquierda: base en test.
  - Derecha: propuesta en test.
- **Misma escala de color** para ambas matrices; los valores son conteos absolutos, no están normalizados.
- **Anotación:** recuadros en las celdas fuera de la diagonal que difieren; en esta ejecución cambian los conteos de 8→1 y 8→7.
- **Frase de lectura:** *"¿Dónde se gana o se pierde al comprimir?"*

**QUÉ DECIR (1:00 min, P3b):**
> "Las matrices de confusión muestran **qué dígitos se confunden con cuáles**. La diagonal son los aciertos; fuera de la diagonal son los errores."
>
> "En la base, el error más frecuente fue confundir el 8 real con el 1 (3 casos); también hubo un 9 clasificado como 4 y otro como 8."
>
> "Con PCA, hubo dos casos de 8 clasificados como 1 y uno como 7; los dos errores de la clase 9 se mantuvieron: uno como 4 y otro como 8. En total ambos modelos cometieron cinco errores, pero cambió la distribución de algunos errores de la clase 8."
>
> "Este es el análisis que responde la pregunta de la diapositiva 3: ¿los detalles descartados eran ruido o ayudaban?"

**Lo que NO se dice:** leer cada celda número por número.

---

### Slide 16 — Tiempos de predicción

**EN LA DIAPOSITIVA**
- **Bar chart:** base (64D) vs propuesta (D_pca), tiempo de predicción en ms.
- **Tabla pequeña:**

| Modelo | D | Tiempo predicción (mediana, ms) |
|---|---|---|
| Base | 64 | 2.205 |
| Propuesta | 21 | 1.391 |
| **Reducción observada** | — | **36.9 %** |

- **Nota:** *"Test: 1 calentamiento descartado y mediana de 5 mediciones; lote de 360 imágenes. Ejecución en Linux con Python 3.13.15; el tiempo depende del equipo."*

**QUÉ DECIR (1:00 min, P3b):**
> "Para validación, cada fold tuvo una llamada de calentamiento descartada y cinco mediciones; su mediana es el tiempo de ese fold y resumimos las 15 medianas con media ± DE. En el test final, también descartamos un calentamiento y reportamos la mediana de cinco mediciones, sin DE porque es una sola evaluación."
>
> "En la medición de test de este equipo, la mediana fue 2.205 ms para la base y 1.391 ms para la propuesta, aproximadamente 36.9 % menos. El lote contiene 360 imágenes y la propuesta incluye la proyección PCA. En validación, las medianas por fold promediaron 1.133 ms para la base y 1.101 ms para la propuesta; esa diferencia menor ilustra que el tiempo depende del lote, del equipo y de la ejecución."
>
> "La medición de test no incluye el ajuste: ambos modelos ya estaban entrenados. En uso real, PCA también requiere costo de ajuste, por lo que estos cronometrajes describen inferencia y no el costo total de entrenamiento más predicción."

**Lo que NO se dice:** "es X veces más rápido" sin aclarar que es a costa de rendimiento (si lo es).

---

### Slide 17 — Discusión

**EN LA DIAPOSITIVA**
- **Tres bloques cortos:**
  - **Qué encontramos:** F1 macro test 0.9859 (base) y 0.9858 (propuesta); diferencia -0.0001.
  - **Qué significa:** la propuesta obtuvo resultados cercanos en esta prueba con 21 en vez de 64 características; la mediana de inferencia observada fue 36.9 % menor en el lote medido.
  - **Qué no podemos afirmar:** no hay prueba de significancia, ni equivalencia, ni superioridad general.

**QUÉ DECIR (1:30 min, P1a):**
> "En esta partición de prueba, la base obtuvo F1 0.9859 y la propuesta 0.9858 con 21 componentes; propuesta menos base es -0.0001. La exactitud fue 0.9861 para ambas."
>
> "La propuesta reduce la representación de 64 a 21 dimensiones. Su F1 en test quedó muy cerca del de la base; el tiempo de inferencia medido también fue menor en este lote. Son observaciones de esta ejecución, no evidencia de equivalencia ni garantía de rendimiento en otros datos o equipos."
>
> "La matriz de confusión muestra que ambos modelos tuvieron cinco errores. La propuesta cambió cómo clasificó algunos ejemplos de la clase 8, mientras que los errores de la clase 9 fueron los mismos."
>
> "Y lo que **no** podemos afirmar: este análisis es descriptivo. No hay prueba de hipótesis, no hay p-valores, no afirmamos significancia, equivalencia ni superioridad general. Las medias y desviaciones estándar resumen las evaluaciones realizadas, y eso es todo."

---

### Slide 18 — Limitaciones y advertencia obligatoria

**EN LA DIAPOSITIVA**
- **Advertencia textual completa (en grande, en una caja):**
  > *«Este análisis es meramente descriptivo y no cuenta con apoyo inferencial. Las medias y desviaciones estándar resumen las evaluaciones realizadas; no demuestran diferencias estadísticamente significativas, equivalencia ni superioridad general».*
- **Tres limitaciones (bullets):**
  - El split del experimento no está agrupado por escritor; no permite medir generalización a escritores completamente no vistos. El tamaño y la diversidad de la colección original también limitan su representatividad.
  - 8×8 píxeles: resolución baja comparada con aplicaciones reales.
  - Un solo split desarrollo/prueba (semilla 42): las semillas 42/43/44 varían los folds de CV, no la partición de prueba.
- **Caveat de media optimista:** la media de validación se usó para elegir y puede ser optimista.

**QUÉ DECIR (1:00 min, P1a):**
> "Este trabajo tiene limitaciones. Primero, el split no está agrupado por escritor, así que no medimos generalización a escritores completamente nuevos. Segundo, 8×8 píxeles es una resolución baja comparada con aplicaciones reales. Tercero, usamos un único split desarrollo/prueba con semilla 42; las tres semillas de CV no miden variación entre distintos splits de prueba."
>
> "Y una advertencia obligatoria, que leeré textual tal como aparece en la diapositiva."
>
> "Esto no es una formalidad: es el marco correcto para interpretar los números. Los resultados describen lo que pasó en estas 15 evaluaciones y esta prueba. No generalizan a toda la población de dígitos manuscritos, ni demuestran que PCA sea mejor o peor en general."

---

### Slide 19 — Conclusiones y trabajo futuro

**EN LA DIAPOSITIVA**
- **Respuesta directa (1 frase grande):**
  > *"En esta prueba, PCA + KNN obtuvo F1 macro 0.9858 con 21 componentes (frente a 64 en la base); su tiempo mediano medido fue 36.9 % menor para el lote de 360 imágenes."*
- **Dos hallazgos:**
  - Para k=3, retener 80 % de varianza redujo más la dimensión (13) pero también el F1 de validación; 90 % fue la configuración PCA seleccionada (21 componentes).
  - Ambos modelos acertaron 355/360 imágenes; con PCA cambiaron algunas confusiones de la clase 8.
- **1 continuación concreta:**
  - Explorar K-Means + pseudoetiquetas (Variante B) para comparar enfoques no supervisados.

**QUÉ DECIR (1:00 min, P1a):**
> "En esta ejecución, PCA con 90 % de varianza y k=3 usó 21 componentes en lugar de 64. En el test reservado obtuvo F1 macro 0.9858 frente a 0.9859 de la base, y la mediana de inferencia fue 1.391 ms frente a 2.205 ms para el lote de 360 imágenes."
>
> "En validación, PCA con 80 % y k=3 tuvo menor F1 que la base; la selección eligió PCA 90 % + k=3 dentro del margen establecido y por su menor dispersión entre las opciones de dimensión 21. En test, ambos modelos tuvieron cinco errores; la distribución de algunos errores de la clase 8 cambió."
>
> "Como continuación natural, la Variante B del proyecto explora K-Means para aprovechar ejemplos sin etiqueta. Comparar ambos enfoques no supervisados daría una visión más completa de cuándo conviene comprimir con PCA y cuándo conviene agrupar con K-Means."

---

### Slide 20 — Referencias

**EN LA DIAPOSITIVA**
- Alpaydin & Kaynak (1998). *Optical Recognition of Handwritten Digits*. UCI ML Repository.
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR.
- Documentación de scikit-learn: `load_digits`, `PCA`, `KNeighborsClassifier`, `StratifiedKFold`.
- Guía del curso: *Proyectos de aprendizaje no supervisado 2026S2*.

**QUÉ DECIR (15 s, P1a):**
> "Estas son las fuentes principales. El dataset está disponible en el repositorio UCI, y toda la implementación usa scikit-learn. ¿Preguntas?"

---

## 3. Diapositivas de respaldo (no se presentan, pero se incluyen)

Prepárenlas en el mismo archivo, **después de la slide 20**:

- **B1:** Tabla completa de las 16 configuraciones (base + 12 propuestas) con F1 train, F1 val, accuracy train, accuracy val, D_pca, tiempo.
- **B2:** Tabla de diferencias pareadas propuesta − base fold a fold (15 filas por configuración).
- **B3:** Detalle del protocolo de tiempos (calentamiento + 5 mediciones + mediana).
- **B4:** Versiones de librerías y parámetros no explorados.
- **B5:** Distribución de clases completa y conteos exactos train/test.
- **B6:** Fundamento matemático de PCA (eigenvectores, covarianza, `whiten=False`).
- **B7:** Scree plot completo (varianza explicada acumulada) si no cupo en la principal.

---

## 4. Frases clave para memorizar (las 6 personas)

Antes del ensayo final, todos deben saber de memoria:

1. **Pregunta de investigación:** *"¿Podemos comprimir los 64 píxeles de Digits sin perder la capacidad de distinguir un dígito de otro?"*
2. **Mejor base:** k = 3, F1 macro validación = 0.9861 ± 0.0064.
3. **Mejor propuesta:** PCA 90 % + k = 3, D_pca = 21, F1 macro validación = 0.9847 ± 0.0070.
4. **Test:** base F1 = 0.9859, propuesta F1 = 0.9858, diferencia propuesta − base = -0.0001; exactitud = 0.9861 en ambas.
5. **Tiempo de test (360 imágenes):** base = 2.205 ms, propuesta = 1.391 ms; reducción observada = 36.9 %.
6. **Regla de selección:** mayor F1 → si Δ≤0.005 → menor D → menor DE → menor k.
7. **Advertencia:** *"Análisis descriptivo, sin apoyo inferencial."*

Si cualquiera de los 6 puede responder esos 7 puntos, están blindados para la defensa cruzada.

---

## 5. Lo que NUNCA deben decir (prohibido por el PDF)

| ❌ No digan | ✅ Digan |
|---|---|
| "PCA mejora significativamente" | "En este test, PCA resultó en F1 0.9858 frente a 0.9859 de la base" |
| "La diferencia es estadísticamente significativa" | "La diferencia pareada media de F1 en validación fue -0.0014 ± 0.0040" |
| "Los modelos son equivalentes" | "En esta prueba, las métricas puntuales fueron cercanas; no evaluamos equivalencia" |
| "Los resultados demuestran que..." | "Los resultados describen que, en estas 15 evaluaciones..." |
| "Con un intervalo de confianza del 95 %" | "Con una desviación estándar muestral de 0.0040 en las diferencias pareadas entre folds" |
| "PCA es mejor que KNN" (si el F1 no lo dice) | "En esta ejecución, PCA + KNN obtuvo F1 0.9858 con 21 componentes, frente a 0.9859 con 64 de la base" |
| "El p-valor fue..." | "No reportamos p-valores porque el análisis es descriptivo" |

---

## 6. Checklist pre-ensayo

- [ ] Las cifras de la presentación coinciden con los CSV/JSON de la última ejecución; los tiempos se identifican como dependientes del equipo.
- [ ] Cada estudiante subió individualmente su evidencia en el apartado del curso y confirmó que la entrega quedó registrada.
- [ ] Las 6 personas saben qué slides presentan y en qué orden.
- [ ] Las transiciones entre bloques están ensayadas en voz alta.
- [ ] La advertencia obligatoria está textual en la slide 18.
- [ ] Las tablas de respaldo (B1-B7) están completas.
- [ ] Los gráficos son PNG a 200 dpi, con el mismo estilo que el notebook.
- [ ] La presentación exportada a PDF está como respaldo.
- [ ] Los 7 números clave están memorizados por todos.
- [ ] El ensayo cronometrado da entre 18 y 20 minutos.
- [ ] Se hizo un ensayo con preguntas al azar (defensa cruzada).