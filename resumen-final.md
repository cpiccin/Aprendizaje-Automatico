# Aprendizaje Automático: resumen para el final

Resumen armado con el material del Drive de la materia (documentos del Prof. Merlino) y tus apuntes de clase. Está ordenado según el formato del final que contó tu compañero:

| Pregunta | Tipo | Dónde está en este resumen |
|---|---|---|
| 1 y 3 | Multiple choice (bien suma 2, mal resta 1) | Todo el documento, en especial la sección 6 |
| 2 | Validar un prompt de un modelo generativo | Sección 2 |
| 4 | Ciclo de vida de ML: secuencia de pasos o un paso puntual | Sección 1 |
| 5 | Caso de estudio: hoja de ruta | Sección 3 (usa 1, 4 y 5) |

Las imágenes están en la carpeta `img/`, al lado de este archivo. Las dos imágenes de tus apuntes (costos y modelo de madurez) siguen enlazadas a tu repositorio de GitHub.

---

## 1. Ciclo de vida de Machine Learning (pregunta 4)

El ciclo de vida de ML es un marco metodológico estructurado, iterativo y recursivo que guía el desarrollo y despliegue de modelos de ML. No es lineal: lo que se descubre en una etapa suele obligar a volver a etapas anteriores. La estructura de 11 pasos de la materia combina la simplicidad de **OSEMN** (Obtener, Depurar, Explorar, Modelar, Interpretar) con la exhaustividad de **CRISP-DM** (centrado en la comprensión del negocio y la preparación de datos), y agrega lo que distingue un prototipo de una solución de producción: explicabilidad, detección de sesgos y MLOps.

![Ciclo de vida de ML](img/ciclo-ml.png)

![Proceso de ML: fuentes de datos, procesamiento, entrenamiento y despliegue](img/proceso-ml.png)

### Los 11 pasos

**1. Definición del problema.** Es el pilar estratégico: un problema mal definido condena el proyecto sin importar el modelo. Se define qué se quiere predecir (la etiqueta o respuesta de destino). Tiene cuatro preguntas:
- *¿Se resolvió antes con ML?* Investigar casos previos para conocer viabilidad, desafíos y soluciones (recomendación, demanda, mantenimiento predictivo, fraude, NLP en atención al cliente).
- *¿Qué datos se usaron y cuántos?* La calidad es la piedra angular ("garbage in, garbage out"). Importan más la representatividad y la calidad que la cantidad. Se identifican fuentes, se documenta su origen y significado y se verifica que haya historia suficiente.
- *¿Qué algoritmos se usaron?* El problema de negocio se traduce en una tarea de ML: clasificación binaria, multiclase, regresión, clustering o detección de anomalías.
- *¿Qué problemas se detectaron?* Calidad de datos (faltantes, inconsistencias, ruido), sesgo en los datos y seguridad y privacidad (envenenamiento de datos, leyes de privacidad).

La etapa termina con un **estudio de viabilidad** (feasibility study): si la organización tiene los recursos (datos, cómputo, personas) y la infraestructura para resolverlo de forma sostenible, cuáles son las limitaciones legales y si ML es la solución correcta.

**2. Definición de una métrica empírica.** La métrica es la brújula del proyecto. Se distinguen la métrica de negocio (por ejemplo, aumentar las ventas) y la métrica del modelo (MAE, precisión), que tiene que ser un indicador cuantitativo de la primera. La elección de la métrica es también una decisión ética: optimizar Precision o Recall cambia a quién se perjudica.

| Métrica | Tipo | Fórmula | Cuándo usarla |
|---|---|---|---|
| Accuracy (exactitud) | Clasificación | (VP+VN)/(VP+VN+FP+FN) | Datasets balanceados. Engaña con clases desbalanceadas. |
| Precision | Clasificación | VP/(VP+FP) | Cuando un falso positivo es caro. |
| Recall (coincidencia) | Clasificación | VP/(VP+FN) | Cuando un falso negativo es caro. |
| F1-Score | Clasificación | 2·P·R/(P+R) | Equilibrio entre Precision y Recall (media armónica). |
| MAE | Regresión | (1/n)·Σ\|real−modelo\| | Fácil de interpretar, mismas unidades que los datos. |
| RMSE | Regresión | √[(1/n)·Σ(real−modelo)²] | Cuando los errores grandes son costosos. |
| R² | Regresión | 1 − Σ(real−modelo)²/Σ(real−media)² | Proporción de varianza explicada. Sube al agregar variables; el R² ajustado lo corrige. |

La base de las métricas de clasificación es la **matriz de confusión** (VP, VN, FP, FN).

**3. Análisis exploratorio de datos (EDA).** Fase interactiva y visual para descubrir patrones, relaciones y anomalías y probar suposiciones, a diferencia del análisis descriptivo, que solo resume. Usa estadísticas descriptivas (media, mediana, desvío, cuartiles) y visualizaciones (histogramas, box plots para outliers, scatter plots para correlación entre dos variables, heat maps de correlación). Es generador de hipótesis y previene el **data leakage** (una variable que contiene información del objetivo). Es la primera línea de defensa contra el sesgo.

**4. Data Wrangling.** Transformar datos brutos en formatos útiles para el análisis. Suele ser la etapa que más tiempo consume, más que el modelado. Incluye manejo de faltantes (eliminar, imputar con media o mediana, o predecirlos con un modelo), corrección de errores e inconsistencias (formatos, duplicados), tratamiento de outliers (no eliminarlos a ciegas: pueden ser fraude o un patrón importante) y transformación y enriquecimiento (combinar con otras fuentes). Detalle en la sección 4.4.

**5. Ingeniería de características.** Transformar los datos en variables de alto valor combinando conocimiento del dominio y técnica. Un modelo simple con buenas características suele superar a uno complejo con malas. Técnicas: binning (continuo a categórico), one-hot encoding, PCA (componentes principales que capturan la mayor varianza), LDA (reduce dimensionalidad maximizando la separación entre clases), escalado Min-Max y estandarización (media 0, desvío 1; obligatoria en algoritmos basados en distancia).

**6. Selección del algoritmo.** No hay un mejor algoritmo universal; es una decisión de compromisos (trade-offs) entre rendimiento, explicabilidad, complejidad, tamaño y dimensionalidad de los datos, y costo y tiempo de entrenamiento e inferencia. La elección afecta al resto del ciclo: un modelo de caja negra obliga a hacer XAI (paso 8); un algoritmo por distancia obliga a estandarizar (paso 5).

| Algoritmo | Problema | Rendimiento | Explicabilidad | Complejidad | Datos |
|---|---|---|---|---|---|
| Regresión logística | Clasificación binaria | Medio | Alta | Baja | Pequeños a medianos |
| Árboles de decisión | Clasificación, regresión | Medio-alto | Alta | Baja | Pequeños a medianos |
| Random Forest | Clasificación, regresión | Alto | Media-baja | Media | Medianos a grandes |
| SVM | Clasificación | Alto | Baja | Media-alta | Pequeños a medianos |
| Redes neuronales | Clasificación, regresión | Muy alto | Muy baja | Alta | Grandes a muy grandes |
| KNN | Clasificación, regresión | Medio | Alta | Baja | Pequeños a medianos |

**7. Evaluación de la métrica.** Probar el modelo con datos que no vio. Se divide en entrenamiento (ajustar el modelo), validación (ajustar hiperparámetros) y prueba (simula datos nuevos). Se detectan **overfitting** (aprende el ruido: muy bien en entrenamiento, mal en prueba) y **underfitting** (demasiado simple: mal en ambos). Si no se alcanza el rendimiento deseado se vuelve a pasos anteriores; la evaluación es el motor de la mejora continua.

**8. Explicación del modelo (XAI).** Disciplina que ataca el problema de la caja negra. Se necesita por confianza, depuración y cumplimiento normativo. **LIME** explica una predicción individual aproximando localmente el modelo complejo con uno simple e interpretable. **SHAP** calcula la contribución de cada variable a una predicción (impacto marginal promedio) y da una visión tanto global como individual.

**9. Detección de sesgos en el dataset.** El sesgo es una desviación sistemática en los datos de entrenamiento que lleva a resultados injustos, discriminatorios o erróneos. Riesgos: inexactitud, riesgo legal y ético (la Ley de IA de la UE prevé multas de hasta 35 millones de euros) y pérdida de confianza. Mitigación: EDA sobre variables sensibles, auditorías de sesgo con participación humana, recolección de datos representativos y técnicas de preprocesamiento para equilibrar grupos. Es una responsabilidad colectiva (datos, ética, negocio).

**10. Generación de interfaz para producción.** Pasar del notebook a un sistema consumible. Se empaqueta el modelo con sus dependencias en un contenedor (**Docker**) para que sea reproducible, y se expone como servicio mediante una **API REST**. Se despliega en endpoints gestionados (AWS SageMaker, escalado automático) o funciones serverless (AWS Lambda, para cargas esporádicas). MLflow ayuda a registrar y empaquetar el modelo.

**11. Pasaje a producción (MLOps).** Conjunto de prácticas, extensión de DevOps, que unifica a científicos de datos, ingenieros de datos y desarrolladores. Beneficios: eficiencia (automatización), reproducibilidad y gobernanza (versionado de código, datos y modelos), precisión (monitoreo continuo y reentrenamiento ante drift) y escalabilidad (Kubernetes). Herramientas: MLflow, Weights & Biases y Comet ML (seguimiento de experimentos), DVC y Pachyderm (versionado de datos), Kubeflow y Prefect (orquestación), AWS SageMaker (plataforma integral).

![MLOps: ML, DEV y OPS](img/mlops.png)

En la notebook *Machine Learning Lifecycle Development* del Drive, el **experiment tracking** consiste en guardar por cada experimento los modelos, parámetros y métricas, con PyCaret registrando en MLflow (`log_experiment = True`) y DVC versionando los datos.

### Roles en el ciclo de vida (tus apuntes)

El **analista de ML** analiza el problema y estudia la viabilidad. El **ingeniero de datos** diseña, construye y mantiene el almacenamiento y procesamiento de datos. El **científico de datos** explora los datos, desarrolla modelos y evalúa resultados. El **ingeniero de MLOps** automatiza y mantiene entrenamiento, despliegue, monitoreo y actualización de modelos.

---

## 2. Validar un prompt y la salida de un modelo generativo (pregunta 2)

### Qué es un prompt

La **ingeniería de prompts** es la habilidad de diseñar y optimizar instrucciones precisas (prompts) para guiar a un LLM al resultado deseado de la forma más eficiente. Un prompt es un texto en lenguaje natural que describe la tarea. Se basa en pensar con claridad el problema antes de escribir: audiencia, formato y propósito.

### Criterios para evaluar el prompt

**Claridad y especificidad.** Directo y sin ambigüedad. "Háblame de la revolución" es vago; "Explica brevemente qué fue la Revolución Industrial y sus consecuencias económicas" es específico.

**Contexto.** La información de fondo que hace la respuesta relevante ("En el contexto de la física, explica...").

**Neutralidad.** Evitar lenguaje tendencioso. "Compara ventajas y desventajas de renovables y fósiles" es neutral; "¿Por qué las renovables son superiores?" introduce sesgo.

**Estilo ROC (Rol-Objetivo-Contexto).** El rol define la persona que adopta la IA y fija tono y perspectiva; el objetivo es la tarea concreta (el "qué"); el contexto da audiencia, tono y datos de trabajo.

| Estilo | Descripción | Cuándo usarlo |
|---|---|---|
| Interrogativo | Pregunta directa | Información puntual |
| Imperativo | Orden clara | Que la IA genere contenido o haga una tarea |
| Declarativo | Aporta contexto o marco | Guiar a un marco de conocimiento |
| Conversacional | Diálogo natural | Interacción tipo asistente |
| ROC | Rol, objetivo y contexto | Tareas complejas y especializadas |

**Técnicas.** *Zero-shot*: sin ejemplos, para tareas simples. *One-shot*: un ejemplo para fijar formato o estilo. *Chain-of-Thought*: pedir que razone paso a paso; mejora problemas lógicos y matemáticos. *Tree-of-Thought*: generar varios próximos pasos posibles y explorar cada uno. *Prompting iterativo*: preguntas de seguimiento para refinar.

### Errores comunes y cómo depurarlos

| Error | Problema | Solución |
|---|---|---|
| Demasiado genérico | Respuesta básica e irrelevante | Especificar objetivo, formato y público |
| Falta de contexto | El modelo adivina el propósito | Dar una muestra de datos o describir la estructura |
| Mezclar todo en un prompt | Respuesta desordenada | Dividir en tareas y pedirlas paso a paso |
| No iterar | Se toma la primera respuesta como única | Seguimiento o pedir variaciones |

Estrategias de depuración: aclarar y refinar; dividir y vencer; **poner a prueba a la IA** pidiéndole que explique su razonamiento o cite fuentes; ajustar el nivel de detalle ("en 50 palabras o menos"). El ciclo es prompt → analizar respuesta → refinar prompt.

### Uso responsable

El prompt es un **vector de sesgo**: un prompt mal formulado puede amplificar estereotipos presentes en los datos de entrenamiento. La responsabilidad de evitar el sesgo también es del usuario. El marco **AI4People** (Floridi et al.) pide promover la transparencia (la IA no es infalible: pedir razonamiento y verificar en otras fuentes) y conciencia del sesgo (redactar solicitudes neutrales).

### Criterios para validar la salida

Del material sobre LLMs y riesgos: un LLM genera texto prediciendo el próximo token, por lo que puede producir **alucinaciones** (contenido plausible pero falso o sin fundamento). Para validar la respuesta conviene revisar si es correcta y verificable en otras fuentes, si cumple lo pedido (formato, audiencia, alcance), si muestra sesgo o falta de neutralidad, si expone datos privados y si su uso necesita supervisión humana (el AI RMF trata a la IA como apoyo y no como sustituto del juicio humano en contextos de alto riesgo). Las siete características de IA confiable del AI RMF (sección 4.3) sirven como lista de chequeo.

### Plantilla para responder la pregunta 2

1. ¿El prompt tiene rol, objetivo y contexto? ¿Qué falta?
2. ¿Es claro y específico o ambiguo?
3. ¿Es neutral o induce una respuesta (sesgo)?
4. ¿Mezcla varias tareas? ¿Conviene dividirlo?
5. ¿Pide formato, extensión, audiencia?
6. ¿Convendría una técnica (one-shot, Chain-of-Thought)?
7. La salida: ¿responde lo pedido, es verificable, tiene alucinaciones, sesgo, datos sensibles?
8. Veredicto: validás o no, y cómo reescribirías el prompt.

---

## 3. Caso de estudio: hoja de ruta (pregunta 5)

Una hoja de ruta para un caso se arma recorriendo los 11 pasos del ciclo de vida y sumando presupuesto, riesgos y operación. Esta es la secuencia sugerida a partir del material:

**a. Entender el problema y su viabilidad.** Traducir el problema de negocio a una tarea de ML (clasificación, regresión, clustering, anomalías). Investigar si se resolvió antes, qué datos y algoritmos se usaron y qué problemas aparecieron. Hacer el estudio de viabilidad: datos, cómputo, personas, limitaciones legales y si ML es la solución correcta. Ubicar a la organización en el **modelo de madurez de IA** (sección 3.2).

**b. Presupuesto y equipo.** Formular el proyecto (idea general, tiempos, algoritmos posibles, equipo tentativo, fechas de inicio y fin) y estimar costos de equipo, almacenamiento y procesamiento. Elegir entorno on-premises o nube según el patrón de carga (sección 3.1). Definir roles: analista de ML, ingeniero de datos, científico de datos, ingeniero de MLOps.

**c. Riesgos (AI RMF).** Con la función MAP, establecer el contexto, el uso previsto, los afectados y la tolerancia al riesgo, y tomar la decisión de proceder o no. Identificar riesgos de sesgo, privacidad, seguridad y explicabilidad.

**d. Métrica.** Fijar la métrica de negocio y la del modelo, justificando el costo de FP frente a FN.

**e. Datos.** EDA, data wrangling, ingeniería de características. Cuidar data leakage y sesgos.

**f. Modelo.** Selección del algoritmo por trade-offs; se puede usar AutoML como línea de base. Evaluar con train/validación/test, controlar overfitting con regularización.

**g. Explicabilidad y sesgos.** XAI (LIME, SHAP) si el modelo es caja negra o el sector es regulado; auditoría de sesgos.

**h. Producción.** Docker + API REST, endpoint gestionado o serverless; MLOps con versionado (DVC), seguimiento de experimentos (MLflow), CI/CD y registro de modelos.

**i. Monitoreo y mantenimiento.** Monitorear drift y rendimiento, definir disparadores de reentrenamiento, despliegue gradual (shadow, canary, A/B). Con MEASURE y MANAGE del AI RMF, medir y responder a los riesgos, incluyendo la posibilidad de desactivar el sistema.

**j. Costos en operación.** Right-sizing, particionamiento de GPU, compresión de modelos, prompts más cortos y control de bucles infinitos (sección 3.1).

### 3.1. Presupuestación y costos (tus apuntes)

La **presupuestación** estima los recursos del proyecto: equipo, hardware, tiempo de desarrollo, almacenamiento y procesamiento. En el modelo de Merlino, el presupuesto inicial es una estimación y no un valor definitivo: puede cambiar por imprevistos o cambios de alcance. Si es muy alto el cliente lo rechaza; si es muy bajo genera pérdidas. Se justifica con el alcance, el tiempo, los algoritmos y tecnologías previstos, el equipo y las fechas tentativas. Es uno de los aspectos más difíciles de la ciencia de datos.

Los principales costos son el **costo del equipo** (sueldos y dedicación), el **costo de almacenamiento** (datos, modelos, resultados) y el **costo de procesamiento** (entrenar, evaluar y ejecutar modelos).

![Principales costos de un proyecto de aprendizaje automático](https://github.com/user-attachments/assets/3ad83533-bc63-4c20-a634-ba1650f24274)

**FinOps** es la disciplina que relaciona las decisiones financieras con el uso de recursos tecnológicos, para controlar y optimizar costos de infraestructura, sobre todo en la nube.

| Componente | On-premises | Nube |
|---|---|---|
| CapEx inicial | Alto (servidores, GPU, infraestructura) | Bajo o nulo (pago por uso) |
| OpEx recurrente | Bajo y predecible (energía, refrigeración, mantenimiento) | Variable y potencialmente alto |
| Escalabilidad | Compleja y costosa | Flexible y bajo demanda |
| Costos ocultos | Personal de TI, redundancia, recuperación ante desastres | Data egress, servicios administrados, sobreaprovisionamiento |
| Control | Mayor control de hardware, seguridad y privacidad | Menor control, posible vendor lock-in |

La nube conviene para cargas intermitentes o experimentales (I+D); la infraestructura propia, para cargas sostenidas y predecibles.

**Optimización del uso de recursos**: right-sizing (ajustar el tamaño de las instancias a la carga real), particionamiento de GPU con NVIDIA MIG, optimización y compresión del modelo, refinamiento de prompts (menos tokens) y control de bucles infinitos.

### 3.2. Modelo de madurez de IA (tus apuntes)

![Modelo de madurez de IA](https://github.com/user-attachments/assets/2697bc10-0397-4a69-b413-67ffad5f6be2)

1. **Conciencia (Awareness):** interés inicial, con riesgo de expectativas exageradas (overhyping).
2. **Activo (Active):** se experimenta con IA en proyectos de ciencia de datos.
3. **Operacional (Operational):** IA en producción que genera valor (optimización de procesos, innovación de productos).
4. **Sistémico (Systemic):** IA generalizada que transforma procesos y cadenas de valor y habilita nuevos modelos de negocio.
5. **Transformacional (Transformational):** la IA es parte de la estrategia y la identidad de la organización.

---

## 4. Temas para el multiple choice

### 4.1. Drift

El **drift** es la degradación del rendimiento de un modelo en producción porque los datos o la relación que aprendió cambian con el tiempo.

**Tipos.** *Data drift o covariate shift*: cambia la distribución de las entradas P(X). *Concept drift*: cambia la relación entre entradas y salida P(Y|X). *Label o prior drift*: cambia la distribución de la variable objetivo P(Y). *Prediction drift*: cambia la distribución de las predicciones del modelo. *Cambios upstream*: cambios en el pipeline o el esquema de los datos (unidades, formatos). El drift **real** afecta P(Y|X) y la frontera de decisión; el **virtual** solo cambia P(X).

**Patrones en el tiempo.** Súbito o abrupto (un concepto nuevo reemplaza al anterior de golpe; conviene reentrenar con ventana deslizante), gradual (transición lenta y continua en la que ambos conceptos conviven un tiempo; conviene ventana expansiva), incremental (pequeños pasos discretos que suman un cambio grande) y recurrente o estacional (conceptos anteriores reaparecen en forma cíclica; se trata con ingeniería de características más que con reentrenamiento).

**Detección.** Pruebas estadísticas sobre distribuciones: Kolmogorov-Smirnov para variables numéricas, Chi-cuadrado para categóricas, **PSI** (menor a 0,1 sin cambio, 0,1 a 0,25 cambio moderado, mayor a 0,25 cambio significativo), distancia de Wasserstein y divergencia Jensen-Shannon. Monitoreo del error en flujo: DDM, EDDM, ADWIN (ventana adaptativa) y Page-Hinkley. Métodos multivariados: MMD, clasificador de dominio (si un clasificador distingue datos de referencia de los actuales, hay drift) y error de reconstrucción de PCA.

| Método | Modo | Librerías |
|---|---|---|
| KS, Chi-cuadrado, clasificador de dominio | Lote | Frouros, Evidently AI, Alibi Detect, NannyML, Pydrift |
| PSI, Wasserstein, Jensen-Shannon | Lote | Evidently AI, NannyML |
| DDM, EDDM, Page-Hinkley | Flujo | Frouros, River |
| ADWIN | Flujo | River |
| MMD | Lote/flujo | Frouros, Alibi Detect |
| Reconstrucción PCA | Lote | NannyML |

**Mitigación.** Reentrenamiento con disparador programado, por caída de rendimiento o por drift detectado; ventana expansiva (todos los datos históricos) o deslizante (solo los recientes); aprendizaje online; ensambles adaptativos; ponderación por importancia (importance weighting).

**MLOps para drift.** Versionado de datos (DVC), feature store, CI/CD, registro de modelos, monitoreo, despliegue shadow, A/B y canary, y el pipeline de preprocesamiento y modelo guardado como un solo artefacto (`sklearn.Pipeline`).

### 4.2. Regularización

La **regularización** es el conjunto de técnicas que reducen el overfitting restringiendo la complejidad del modelo para que generalice mejor. Se apoya en el **compromiso sesgo-varianza**: un modelo muy simple tiene alto sesgo (underfitting) y uno muy complejo, alta varianza (overfitting). La regularización acepta un poco más de sesgo para bajar mucho la varianza.

**Regularización explícita.** Se agrega a la función de pérdida un término de penalización multiplicado por **λ**, que controla la fuerza: con λ = 0 no hay regularización; con λ muy alto el modelo se vuelve demasiado simple.

| | Ridge (L2) | Lasso (L1) | Elastic Net |
|---|---|---|---|
| Penalización | λ·Σw² | λ·Σ\|w\| | Combinación de L1 y L2 |
| Efecto en coeficientes | Encogimiento (shrinkage) | Dispersión (sparsity): lleva coeficientes a cero | Dispersión agrupada y encogimiento |
| Selección de variables | No | Sí, automática | Sí, con variables correlacionadas |
| Multicolinealidad | La maneja muy bien | Mal (selección inestable) | Diseñado para ello |
| Uso | La mayoría de las variables son relevantes | Muchas variables irrelevantes; interpretabilidad | Variables correlacionadas y se busca dispersión |

**Regularización implícita** (sobre todo en redes neuronales): *weight decay* (L2 sobre los pesos), *data augmentation* (actúa sobre el espacio de datos; suele dar las mayores ganancias con pocos datos), *dropout* (apaga neuronas al azar, evita la co-adaptación y actúa como un ensamble implícito) y *early stopping* (corta el entrenamiento cuando el error de validación deja de mejorar). Su efecto combinado suele ser mayor que la suma de cada una.

### 4.3. AI Risk Management Framework (NIST AI RMF 1.0)

Marco voluntario del NIST para gestionar los riesgos de la IA y fomentar su desarrollo y uso responsable y confiable. Los riesgos de la IA son **sociotécnicos**: surgen de la interacción entre la tecnología y el contexto social, no solo de fallos técnicos.

**Siete características de IA confiable**, interdependientes y con compensaciones entre sí (por ejemplo, privacidad frente a precisión, o precisión frente a explicabilidad):
1. **Validez y confiabilidad**: el sistema funciona como debe en distintas condiciones; sin esto, el resto carece de sentido.
2. **Seguridad**: no conduce a estados que pongan en riesgo la vida, la salud, la propiedad o el ambiente.
3. **Robustez y resiliencia**: mantiene el rendimiento ante eventos adversos o cambios del entorno y se degrada de forma segura.
4. **Rendición de cuentas y transparencia**: hay información disponible sobre el sistema y los responsables pueden ser identificados.
5. **Explicabilidad e interpretación**: se entienden los mecanismos del sistema y el significado de sus salidas.
6. **Mejora de la privacidad**: privacidad desde el diseño, con tecnologías de mejora de la privacidad (PETs).
7. **Equidad con gestión de sesgos nocivos**.

**Cuatro funciones del núcleo**, cíclicas e iterativas:
- **GOVERN**: transversal a las otras tres. Cultura de gestión de riesgos, políticas, roles y rendición de cuentas, diversidad del equipo, participación de actores externos.
- **MAP**: contextualizar. Propósito, usos, leyes aplicables, afectados, tolerancia al riesgo, costos y beneficios; decisión de proceder o no antes de desplegar.
- **MEASURE**: analizar, evaluar y monitorear riesgos con métodos cuantitativos y cualitativos, y documentar los que no se pueden medir.
- **MANAGE**: asignar recursos y responder a los riesgos según la tolerancia al riesgo; incluye la capacidad de desactivar el sistema y comunicar incidentes.

Desafíos: medir el riesgo, definir la tolerancia, priorizar e integrarlo en la organización. La supervisión humana sigue siendo indispensable. El marco se integra con la gestión de riesgos empresariales (ERM) y usa **perfiles** para aplicarlo a un caso o sector concreto.

### 4.4. Data wrangling en AutoML

Tipos de datos faltantes: **MCAR** (faltan completamente al azar), **MAR** (la falta depende de otras variables observadas) y **MNAR** (la falta depende del propio valor faltante). Imputación por media, mediana, moda, KNN o modelos. Outliers por **IQR** (fuera de Q1 − 1,5·IQR o Q3 + 1,5·IQR) o **Z-score**. Escalado (Min-Max, estandarización) y codificación (one-hot para categóricas sin orden, label encoding para ordinales).

### 4.5. AutoML

El **AutoML** automatiza el pipeline de ML: preparación de datos, ingeniería de características, selección de modelos, optimización de hiperparámetros y ensamblado.

![Pipeline de AutoML](img/automl-pipeline.png)

![Etapas de AutoML](img/automl-etapas.png)

**Pilares técnicos.** *Ingeniería de características automatizada*: imputación, outliers, codificación, variables derivadas (día de la semana desde una fecha), TF-IDF o embeddings para texto, PCA. Le falta conocimiento del dominio, así que necesita supervisión humana. *Selección de modelos y HPO*: grid search, random search y **optimización bayesiana** (modelos probabilísticos que eligen las configuraciones más prometedoras con menos iteraciones; la usa Auto-sklearn). *NAS* (Neural Architecture Search): diseño automático de la topología de redes neuronales (Google Cloud AutoML). *Ensembling*: **bagging** (mismo modelo en subconjuntos, reduce varianza), **boosting** (secuencial, corrige errores previos) y **stacking** (un meta-modelo combina modelos base; H2O AutoML apila GLM, Random Forest, GBM, XGBoost y redes).

![Ecosistema de AutoML](img/automl-ecosistema.png)

Herramientas: **PyCaret** (low-code en Python, usado en las notebooks), **H2O AutoML**, Auto-sklearn, AWS SageMaker Autopilot, Azure AutoML, Google Cloud AutoML.

**Limitaciones.** *Explicabilidad*: el problema de la caja negra en sectores regulados; algunas herramientas ofrecen XAI (Google "glassbox", H2O Driverless AI con SHAP y dependencia parcial). *Sesgo algorítmico*: el AutoML lo propaga y amplifica, no lo resuelve; la mitigación es responsabilidad humana. El científico de datos pasa a ser curador de datos y estratega del problema.

### 4.6. LLMs

Un **LLM** es una red neuronal profunda que comprende y genera texto. "Grande" por la cantidad de parámetros y de datos de entrenamiento. Jerarquía: IA ⊃ ML ⊃ DL ⊃ LLM. **Comportamientos emergentes**: tareas para las que no fue entrenado explícitamente (traducir, clasificar) que surgen de la escala.

**Arquitectura Transformer.** *Self-attention*: pondera la importancia de cada token respecto de los demás con tres vectores, Query (el token actual), Key (propiedades de los otros tokens) y Value (la información que se combina); los pesos salen de Q·K escalado y softmax. *Atención causal*: enmascara tokens futuros (−∞ antes del softmax) para generar de izquierda a derecha. *Multi-head attention*: varias atenciones en paralelo que capturan aspectos distintos. Además: conexiones residuales (evitan el desvanecimiento del gradiente), layer normalization y red feed-forward.

**Ciclo de construcción.** *Preentrenamiento* con predicción del próximo token sobre texto sin etiquetar (modelo base). *Fine-tuning* de clasificación (salida en categorías) o de instrucciones (seguir órdenes). **LoRA** y **QLoRA** ajustan pocos parámetros (QLoRA además cuantiza) para reducir costo. Pérdida: entropía cruzada; métrica: **perplejidad** (menor es mejor). Decodificación: greedy, temperatura (más alta, más aleatoria) y top-k. Riesgos: alucinación, sesgo y *unlearning* (hacer que el modelo olvide información).

### 4.7. Agentes inteligentes

Un **agente racional** percibe su entorno mediante sensores y actúa sobre él mediante actuadores para maximizar una medida de rendimiento. Propiedades: **autonomía**, **reactividad**, **proactividad** y **habilidad social**. Tipos: de reflejo simple (actúan solo según la percepción actual), basados en modelos (mantienen un estado interno para entornos parcialmente observables), basados en objetivos y basados en utilidad (eligen entre varias formas de alcanzar el objetivo con una función de utilidad). Un **sistema multiagente (MAS)** coordina varios agentes.

Plataformas vistas: **n8n** (automatización de flujos, open source, con reintentos y respaldo), **Zapier** (automatización no-code), **AutoGen** (framework de agentes conversables con roles) y **ML-Star** de Google (agente especializado en ingeniería de ML: busca en la web enfoques actuales para la solución inicial, la refina por ablación sobre el bloque de código de mayor impacto e incluye depurador, verificador de data leakage y ensamblado). De Zapier a AutoGen y ML-Star crecen la autonomía y la complejidad.

**Evaluación y operación.** Métricas de tarea y de calidad, human-in-the-loop (HITL), pruebas adversariales, LLM-as-judge y observabilidad con MELT (métricas, eventos, logs y trazas) y tracing. Riesgo operativo: el **costo descontrolado de API** cuando un agente entra en un bucle infinito o hace llamadas excesivas a herramientas.

### 4.8. DS-Agent

**DS-Agent** es un agente que combina un LLM con **razonamiento basado en casos (CBR)** para automatizar tareas de ciencia de datos. El CBR tiene cuatro pasos: **Retrieve** (recuperar casos similares de un banco de casos, como soluciones de Kaggle), **Reuse** (adaptarlos), **Revise** (corregir según la retroalimentación) y **Retain** (guardar la nueva solución exitosa).

![DS-Agent: etapas de desarrollo y despliegue](img/ds-agent.png)

**Etapa de desarrollo**: Retrieve → RankRevise (reordenar casos según la retroalimentación) → Reuse (un Planner arma el plan del experimento) → Execute (Programmer escribe el código, Debugger lo corrige, Logger resume resultados) → Retain, con un bucle de revisión. **Etapa de despliegue**: recupera soluciones similares del banco y las adapta (Adapt) sin el bucle completo, lo que reduce el costo más de 90% (de USD 1,60 a USD 0,135 por ejecución). La idea central es que la arquitectura del agente (reusar experiencia) pesa tanto como el tamaño del LLM.

---

## 5. Notebooks del Drive (para tener presente)

*AutoML - Intro & PyCaret*: introducción a AutoML con PyCaret (las imágenes de ciclo de vida y ecosistema de AutoML vienen de esa carpeta). *Machine Learning Lifecycle Development*: experiment tracking con PyCaret, MLflow, DVC y DagsHub sobre un dataset de churn de telecomunicaciones: configurar, comparar modelos, elegir el mejor, guardar y cargar el pipeline.

---

## 6. Preguntas de práctica

**Multiple choice**

1. En un dataset con 1% de positivos, un modelo que siempre predice negativo tiene: (a) Recall alto (b) Accuracy alta y Recall nulo (c) Precision alta (d) F1 alto.
2. ¿Qué regularización puede llevar coeficientes exactamente a cero? (a) Ridge (b) Lasso (c) Dropout (d) Early stopping.
3. Si cambia P(Y|X) pero no P(X), hay: (a) data drift (b) concept drift (c) label drift (d) drift virtual.
4. Un PSI de 0,3 indica: (a) sin cambio (b) cambio moderado (c) cambio significativo (d) error de cálculo.
5. ¿Qué función del AI RMF es transversal a las demás? (a) MAP (b) MEASURE (c) MANAGE (d) GOVERN.
6. LIME explica: (a) la importancia global del modelo (b) una predicción individual con un modelo local simple (c) solo modelos lineales (d) la matriz de confusión.
7. En DS-Agent, ¿qué paso guarda la solución exitosa en el banco de casos? (a) Retrieve (b) Reuse (c) Revise (d) Retain.
8. ¿Qué técnica de ensembling usa un meta-modelo? (a) Bagging (b) Boosting (c) Stacking (d) Dropout.

Respuestas: 1b, 2b, 3b, 4c, 5d, 6b, 7d, 8c.

**Validación de prompt**

9. Prompt: "Decime por qué los autos eléctricos son mejores y armame un informe con gráficos, costos y proyecciones." ¿Lo validás? Revisá neutralidad, mezcla de tareas, contexto, audiencia y formato, y reescribilo con ROC.

**Ciclo de vida**

10. Explicá la diferencia entre el paso 7 (evaluación) y el paso 11 (MLOps) y por qué el ciclo es iterativo.
11. ¿Qué se analiza en el estudio de viabilidad y en qué paso ocurre?

**Caso de estudio**

12. Un banco quiere predecir qué clientes dejarán de pagar un crédito. Tiene datos históricos de 5 años y poco equipo de datos. Armá la hoja de ruta: problema y viabilidad, métrica (FP frente a FN), presupuesto y entorno (on-premises o nube), riesgos y sesgos según AI RMF, datos, modelo y XAI, producción y monitoreo de drift.
