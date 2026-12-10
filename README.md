# Políticas de parada con aprendizaje reforzado

Proyecto del curso de aprendizaje reforzado: comparar reglas de parada para Self-Consistency usando respuestas ya generadas por modelos de lenguaje. El paso 1 prepara el banco de datos; los siguientes pasos implementarán el simulador y las políticas.

## Inicio rápido en esta instalación

El entorno virtual del proyecto está en `~/RL/proyecto-RL/.venv`. Actívalo antes de ejecutar el proyecto:

```bash
cd ~/RL/proyecto-RL
source .venv/bin/activate
python data.py --help
```

La activación debe repetirse en cada terminal nueva. Si aparece `ModuleNotFoundError: No module named 'numpy'`, comprueba que estás usando el Python de ese entorno:

```bash
which python
python -m pip show numpy
```

`which python` debe apuntar a `~/RL/proyecto-RL/.venv/bin/python` (con la ruta completa de tu usuario). Si falta alguna dependencia, instálala dentro del entorno:

```bash
python -m pip install -r requirements.txt
```

También puedes ejecutar el script sin activar el entorno, indicando su intérprete:

```bash
.venv/bin/python data.py --help
```

## Setup desde cero

Se necesita Python 3 con soporte de `venv` y `pip`. La instalación actual se ha comprobado con Python 3.14.4; las versiones de las dependencias están fijadas en `requirements.txt`.

Si todavía no tienes el entorno `.venv` dentro del repositorio, créalo e instala las dependencias:

```bash
cd ~/RL/proyecto-RL
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import numpy; import matplotlib; print('Dependencias disponibles')"
```

El entorno pertenece a este proyecto y está excluido de Git mediante `.gitignore`. Usa siempre `python -m pip` después de activarlo para instalar en el mismo intérprete que ejecuta el código. Si necesitas cambiar de ubicación un entorno en una instalación nueva, recréalo en el destino e instala `requirements.txt`: sus scripts pueden contener rutas absolutas.

## Datos de entrada

Los datos son salidas publicadas por [AdaptiveConsistency](https://github.com/Pranjal2041/AdaptiveConsistency), en formato JSONL: una pregunta por línea, con sus respuestas generadas y su etiqueta correcta. No necesitas una API ni ejecutar un LLM.

En esta instalación ya están descargados. La estructura utilizada es:

```text
~/RL/
├── AdaptiveConsistency/
│   └── adaptive_consistency_outputs/
│       └── code-davinci-002/
│           └── gsm/
│               └── gsm_seed1.jsonl
└── proyecto-RL/
    ├── .venv/
    ├── data.py
    ├── DATA.md
    └── requirements.txt
```

Para una instalación nueva, el repositorio de AdaptiveConsistency incluye `download_outputs.sh`, que descarga las salidas con `gdown` y las extrae con `unzip`. Ejecútalo desde su carpeta con el entorno activado y verifica dónde quedaron los archivos extraídos. Si la ubicación difiere de la estructura anterior, indica la carpeta que contiene los subdirectorios de modelos mediante `--outputs`.

## Ejecutar el paso 1

Desde `~/RL/proyecto-RL`, con el entorno activado:

```bash
python data.py inspeccionar --modelo code-davinci-002 --dataset gsm
python data.py construir --modelo code-davinci-002 --dataset gsm --semillas 1
```

La ruta predeterminada de entrada es `../AdaptiveConsistency/adaptive_consistency_outputs`. Para usar otra carpeta, la opción global va antes del subcomando:

```bash
python data.py --outputs /ruta/a/las/salidas construir --modelo code-davinci-002 --dataset gsm --semillas 1
```

Se generan, en el directorio actual:

- `bank.npz`: banco numérico con respuestas, referencias, etiquetas, particiones y semilla de división.
- `figuras/hist_moda.png`: proporción de votos de la líder.
- `figuras/hist_margen.png`: margen entre la líder y la segunda respuesta.

Puedes omitir las figuras con `--sin-graficos`. Con la configuración elegida, el banco contiene 1.316 preguntas con 64 muestras cada una, distribuidas en 790 de entrenamiento, 263 de validación y 263 de prueba. El control SC con las reglas de ASC y las primeras 40 muestras da 81,26 % sobre las 1.318 preguntas originales.

El detalle de las convenciones, campos y resultados está en [DATA.md](DATA.md).

## Archivos y Git

El código, la documentación y `requirements.txt` se versionan. El banco, las figuras y los entornos virtuales son archivos locales; están excluidos por `.gitignore` o se ubican fuera del repositorio. El banco y las figuras se regeneran con el comando de construcción.
