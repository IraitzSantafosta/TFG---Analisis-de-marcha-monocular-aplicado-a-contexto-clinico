# Análisis de marcha mediante visión por computador monocular en hidrocefalia normotensiva idiopática (HNTi)

Código fuente del Trabajo de Fin de Grado **"Análisis de marcha mediante visión
por computador monocular: comparativa de modelos de pose estimation aplicado en
contexto clínico"**.

Grado en Inteligencia Artificial · UPV/EHU · Iraitz Santafosta Chamorro

Dirección: Unai Elordi Hidalgo y Elsa Fernández Gómez de Segura.

---

<!-- DEMO VISUAL: para insertar el GIF del esqueleto 3D avanzando, sube el
     archivo a docs/demo.gif y descomenta la línea de imagen de abajo. -->
<!-- ![Reconstrucción 3D de la marcha avanzando con la velocidad real del paciente](docs/demo.gif) -->

<p align="center">
  <em>Reconstrucción 3D de la marcha a partir de un vídeo monocular:<br>
  el esqueleto avanza con la velocidad real del paciente.</em>
</p>

---

## Resumen

Este repositorio contiene la implementación de un sistema de análisis cuantitativo
de la marcha a partir de vídeo monocular, diseñado para extraer parámetros clínicos
de pacientes con hidrocefalia normotensiva idiopática (HNTi) grabados realizando el
test *Timed Up and Go* (TUG) con una cámara convencional.

El sistema integra dos ramas de procesamiento:

- **Ruta 2D:** detección de pose con **YOLO11** + calibración por **homografía**,
  para obtener parámetros métricos (velocidad de marcha en cm/s y base de
  sustentación en cm).
- **Ruta 3D:** reconstrucción del esqueleto con **HMR2 / 4D-Humans**, extracción de
  11 *features* biomecánicas y clasificación de las fases del TUG mediante un
  **BiLSTM** con decodificación de Viterbi y prior bayesiano, del que se derivan los
  parámetros temporales (cadencia, tiempo de ciclo, fase de apoyo).

La extracción temporal se valida contra *ground truth* **Vicon** sobre el conjunto
de datos público **GPJATK**.

> **Nota sobre los datos:** por motivos de protección de datos (RGPD/LOPDGDD), este
> repositorio **no contiene los vídeos ni los datos clínicos de los pacientes**.
> Incluye únicamente el código y, cuando procede, datos de ejemplo anonimizados o
> procedentes de conjuntos públicos.

---

## Estructura del repositorio

```
.
├── pose_2d/             # Detección de pose 2D y comparativa de detectores
├── reconstruccion_3d/   # Reconstrucción 3D (HMR2/4D-Humans) y visualización
├── clasificador_fases/  # BiLSTM, Viterbi+prior, entrenamiento y grid search
├── parametros_clinicos/ # Extracción de parámetros y calibración por homografía
├── validacion/          # Validación frente a ground truth Vicon (GPJATK)
├── graficas/            # Generación de figuras y dashboards por paciente
├── requirements.txt     # Dependencias
└── README.md
```

---

## Componentes principales

### 1. Estimación de pose 2D (`pose_2d/`)
Detección de los 17 *keypoints* COCO con YOLO11 y comparativa cuantitativa frente a
MediaPipe y OpenPose sobre las cámaras sagitales de GPJATK.

### 2. Reconstrucción 3D (`reconstruccion_3d/`)
Extracción del esqueleto SMPL tridimensional por fotograma mediante HMR2/4D-Humans,
y visores 3D para inspeccionar las secuencias reconstruidas.

### 3. Clasificador de fases del TUG (`clasificador_fases/`)
Implementación del clasificador BiLSTM sobre las 11 *features* biomecánicas, con
decodificación de Viterbi y prior bayesiano para imponer coherencia temporal.
Incluye el entrenamiento con validación *Leave-One-Patient-Out* (LOPO-CV) y el
*grid search* de hiperparámetros (144 combinaciones).

### 4. Extracción de parámetros clínicos (`parametros_clinicos/`)
Cálculo de la velocidad de marcha por tramos continuos, la base de sustentación, la
cadencia, el tiempo de ciclo y la fase de apoyo. Incluye la calibración métrica por
homografía (píxeles → cm) y el filtrado de velocidades fisiológicamente imposibles.

### 5. Validación (`validacion/`)
Comparación de los parámetros temporales extraídos automáticamente frente al
*ground truth* Vicon del conjunto GPJATK (MAE, sesgo, correlación de Pearson y
gráficos de Bland-Altman).

### 6. Gráficas y dashboards (`graficas/`)
Generación de las figuras de la memoria: boxplots por momento clínico, evolución
individual de pacientes y *dashboards* biomecánicos.

---

## Instalación

Requiere **Python 3.10+**. Se recomienda usar un entorno virtual:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Los modelos pesados (YOLO11, HMR2/4D-Humans) y sus pesos deben instalarse siguiendo
las instrucciones de sus repositorios oficiales:

- YOLO11 (Ultralytics): https://github.com/ultralytics/ultralytics
- 4D-Humans / HMR2: https://github.com/shubham-goel/4D-Humans

---

## Estructura de datos esperada

Los datos clínicos **no se incluyen** en el repositorio. Para ejecutar el pipeline
con datos propios, se espera la siguiente organización (rutas relativas configurables
al inicio de cada script):

```
datos/
├── yolo/
│   └── keypoints_json/
│       └── <video>_keypoints.json     # salida de YOLO11: 17 keypoints por frame
├── homografias/
│   └── <video>_homografia.json        # matriz H 3x3 (píxeles → cm)
└── frames/
    └── <video>/frame_XXXX.png         # frames para calibración

pkls_paciente/
└── <video>/
    └── frame_XXXX_0.pkl               # esqueleto 3D HMR2 (pred_keypoints_3d)

etiquetas/
└── <video>_labels.csv                 # columnas: frame, fase (0-4)

features/
└── <video>_features.csv               # las 11 features biomecánicas

resultados/
└── parametros_clinicos_hnti.csv       # CSV maestro de salida
```

**Formatos:**

- **keypoints JSON:** `{"metricas": {"resolucion": "WxH", "fps": 30.0}, "frames": [{"15": {"x":.., "y":.., "vis":..}, "16": {...}}, ...]}` (índices COCO: 15 = tobillo izq., 16 = tobillo der.).
- **homografía JSON:** `{"homografia_aplicable": true, "H": [[...],[...],[...]]}`.
- **PKL 3D:** diccionario con la clave `pred_keypoints_3d`, array `(45, 3)` en metros (sistema SMPL). Índices de tobillo: 11 (der.), 14 (izq.).
- **etiquetas CSV:** columnas `frame` y `fase` (0=Sentado, 1=Levantándose, 2=Caminando, 3=Girando, 4=Sentándose).

La parte **reproducible públicamente** es la validación sobre GPJATK: `validacion/descargar_gpjatk.py` descarga el dataset y `validacion/validacion_parametros_sagital.py` reproduce el MAE de 0,171 s frente a Vicon, sin necesidad de datos clínicos.

---

## Uso

Cada carpeta contiene los scripts correspondientes a su etapa del *pipeline*. El
flujo general es:

1. **Detección/reconstrucción** del vídeo de entrada (rutas 2D y 3D).
2. **Clasificación de fases** del TUG con el BiLSTM para aislar los tramos de marcha.
3. **Extracción de parámetros** clínicos (métricos y temporales).
4. **Validación / generación de gráficas**.

> El sistema fue desarrollado y probado sobre vídeos clínicos reales que no se
> distribuyen. Para reproducir las distintas etapas se recomienda partir de datos
> propios o de conjuntos públicos como GPJATK.

---

## Licencia

Este código se publica con fines académicos, como material complementario del
Trabajo de Fin de Grado. Para cualquier otro uso, contactar con el autor.
