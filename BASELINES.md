# Políticas de referencia (`baselines.py`)

## Funcionalidad

[baselines.py](baselines.py) implementa tres reglas de parada para comparar con DP y Q-learning: Self-Consistency con presupuesto fijo, margen y AdaptiveConsistency (ASC). También define las grillas de parámetros del experimento con horizonte 16.

Las políticas reciben los estados calculados por [sim.py](sim.py) y devuelven decisiones de parada. No muestrean respuestas, no entrenan, no consultan etiquetas y no calculan métricas.

```text
Estados de sim.trayectorias → política y parámetro → máscara → sim.evaluar
```

## Funciones resumidas

| Función | Regla de parada | Parámetro |
|---|---|---|
| `politica_sc(estados, N)` | Solicita parar cuando `n >= N` | Presupuesto entero entre 1 y el horizonte |
| `politica_margen(estados, m)` | Solicita parar cuando `n1 - n2 >= m` | Margen entero positivo |
| `politica_asc(estados, umbral=0.95)` | Solicita parar cuando la confianza Beta alcanza el umbral y `n1 > 0` | Confianza entre 0 (excluido) y 1 (incluido) |

Las tres reciben un arreglo `[Q, S, T, 6]`, cuyo último eje sigue `sim.CAMPOS`:

```python
CAMPOS = ("n1", "n2", "n3", "k", "n", "lider")
```

Devuelven una máscara booleana `[Q, S, T]`: `True` significa que la política solicita parar en ese instante. `Q` es el número de preguntas, `S` las secuencias por pregunta y `T` el horizonte. Cada decisión usa solo las observaciones del instante correspondiente.

## Reglas y convenciones

### SC con presupuesto fijo

`politica_sc` usa el total de muestras `n`, incluidas las inválidas. Con líder disponible, el evaluador detiene la ejecución exactamente en `N`.

Se utiliza `n >= N` para mantener la solicitud activa si al llegar al presupuesto no hay votos válidos. En ese caso el evaluador continúa hasta obtener una líder o alcanzar el horizonte; por eso el costo realizado puede superar el presupuesto nominal `N`. El parámetro se valida contra el horizonte de los estados recibidos.

### Regla de margen

`politica_margen` compara los dos mayores conteos de respuestas válidas. Un margen mayor exige una separación mayor entre la líder y su competidora. Si la condición nunca se cumple, el evaluador termina en el horizonte.

### ASC con criterio Beta

La confianza es:

```text
Pr[Beta(n1 + 1, n2 + 1) >= 0.5]
```

Se calcula mediante `scipy.special.betaincc(n1 + 1, n2 + 1, 0.5)`. Es la misma probabilidad que el repositorio original calcula integrando `x**n1 * (1-x)**n2` entre 0,5 y 1 y normalizando por la integral entre 0 y 1. La implementación vectorizada permite calcularla para todos los estados.

La comparación es `confianza >= umbral`. El valor predeterminado 0,95 coincide con el del criterio original; cambiar el umbral cambia la exigencia de parada, no la fórmula. Sin votos válidos, la política devuelve `False`.

Para todas las reglas, `sim.evaluar` aplica las restricciones comunes: descarta solicitudes sin líder, selecciona la primera parada permitida y fuerza el cierre en el último instante. La regla de desempate pertenece al cálculo de trayectorias, no a estas políticas.

## Grillas del experimento

| Constante | Contenido | Cantidad |
|---|---|---:|
| `NMAX` | Horizonte usado para construir las grillas: 16 | — |
| `PRESUPUESTOS_SC` | Enteros de 1 a 16 | 16 |
| `MARGENES` | Enteros de 1 a 16 | 16 |
| `UMBRALES_ASC` | Confianzas Beta distintas de los pares admisibles | 71 |

Los pares admisibles cumplen `n1 >= 1`, `0 <= n2 <= n1` y `n1 + n2 <= 16`. Hay 80 pares y 71 valores distintos de confianza. Se calculan al importar el módulo, sin consultar datos de entrenamiento, validación ni prueba.

En total se recorren **103 configuraciones**. Algunas pueden producir el mismo comportamiento de primera parada: la grilla conserva los parámetros aunque sus resultados coincidan. El margen 16 equivale a esperar al horizonte. Si se cambia el horizonte experimental, hay que regenerar las grillas; cambiar solo el largo de las secuencias no actualiza estas constantes.

## Uso

Desde `~/RL/proyecto-RL`, activa el entorno:

```bash
source .venv/bin/activate
```

El módulo se importa desde Python. Ejecutar `python baselines.py` solo carga las definiciones; no corre experimentos ni imprime resultados.

Este ejemplo compara un parámetro de cada familia usando las mismas secuencias de validación:

```python
from sim import SEMILLAS, cargar_banco, generar_secuencias, trayectorias, evaluar
from baselines import politica_sc, politica_margen, politica_asc, NMAX

banco = cargar_banco()
indices = banco["idx_val"]
secuencias = generar_secuencias(banco, indices, nmax=NMAX, semilla=SEMILLAS["val"])
estados = trayectorias(secuencias)

configuraciones = [
    ("SC N=4", politica_sc, 4),
    ("Margen m=2", politica_margen, 2),
    ("ASC umbral=0.95", politica_asc, 0.95),
]

for nombre, politica, parametro in configuraciones:
    paradas = politica(estados, parametro)
    resultados = evaluar(banco, indices, estados, paradas)
    print(nombre)
    print("  Muestras promedio:", resultados["N"].mean())
    print("  Desacuerdo:", 1 - resultados["acuerdo"].mean())
    print("  Accuracy GSM8K:", resultados["acierto"].mean())
```

Para recorrer las grillas completas, se usan `PRESUPUESTOS_SC`, `MARGENES` y `UMBRALES_ASC` como parámetros de sus respectivas funciones, reutilizando `estados` y conservando los resultados de cada configuración.

## Verificación contra ASC original

```bash
python tests/chequeo_asc.py
```

[chequeo_asc.py](tests/chequeo_asc.py) utiliza `politica_asc` y la compara con el evaluador original sobre las primeras 40 respuestas en orden, con umbral 0,95. Las paradas coinciden; ambos utilizan 18.200 muestras. La accuracy es 81,26 % para ASC original y 81,41 % para el proyecto.

La diferencia se explica por el desempate: ASC conserva la primera respuesta en aparecer y el proyecto la primera en alcanzar el conteo. Hay 10 líderes distintas en empates finales; solo dos cambian el acierto. El detalle está en [SIM.md](SIM.md).

## Alcance actual

Este módulo no selecciona fronteras de Pareto ni interpola presupuestos, guarda resultados o genera figuras. Esas tareas corresponden a la coordinación y análisis de experimentos.

Según el protocolo del proyecto, se conservan los resultados de todas las configuraciones y se selecciona en validación la frontera de cada familia usando costo y desacuerdo. Una política domina a otra si tiene igual o menor costo e igual o menor desacuerdo, con al menos una mejora estricta. Las políticas y decisiones de comparación se congelan antes de abrir prueba.
