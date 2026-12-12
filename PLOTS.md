# Figuras de resultados (`plots.py`)

## Funcionalidad

[plots.py](plots.py) genera las dos curvas error–costo a partir de resultados y fronteras ya seleccionadas:

1. Desacuerdo con la referencia del banco frente a muestras promedio.
2. Error frente a la respuesta correcta de GSM8K frente a muestras promedio.

```text
Resultados NPZ + selección guardada → verificación de procedencia → PNG y PDF
```

El módulo no vuelve a simular, evaluar políticas, seleccionar fronteras ni calcular pesos de interpolación. Los cálculos y la selección pertenecen a [analisis.py](analisis.py).

## Funciones resumidas

| Función | Qué hace | Devuelve |
|---|---|---|
| `graficar_curvas(resultados, resumen, fronteras, carpeta="figuras")` | Dibuja las dos métricas usando todos los puntos y las fronteras recibidas | Diccionario con rutas PNG y PDF por métrica |
| `main()` | Lee los argumentos, carga resultados y selección, verifica su correspondencia y llama al dibujo | Imprime las rutas generadas |

`graficar_curvas` recibe:

- `resultados`: diccionario de arreglos del archivo de `experimentos.py`, con las familias y los metadatos que aparecerán en las figuras.
- `resumen`: vectores `costos`, `desacuerdos` y `errores_gsm8k`, alineados con las configuraciones del archivo.
- `fronteras`: diccionario de familia a índices globales de las políticas seleccionadas. Por ejemplo, `fronteras["sc"]` contiene posiciones del archivo completo, no del subconjunto de SC.
- `carpeta`: directorio donde se escribirán las figuras.

Las claves del resultado son `desacuerdos` y `errores_gsm8k`. Cada una contiene `png` y `pdf`, cuyos valores son rutas `Path`.

## Representación de los resultados

El eje horizontal muestra `E[N]`, el número promedio de muestras utilizadas. El eje vertical muestra proporciones como porcentajes: desacuerdo en la primera figura y error GSM8K en la segunda. Un valor menor es mejor en ambos ejes.

Para cada familia:

- Los puntos tenues representan todas las configuraciones, incluidas las dominadas. Los puntos coincidentes pueden superponerse.
- Las líneas y los marcadores destacados unen las políticas de la frontera recibida.
- El color es consistente entre ambas figuras: SC azul, margen naranja y ASC verde.

**Las dos figuras utilizan los mismos índices de frontera y su mismo orden.** No se vuelve a seleccionar una frontera según el error frente a GSM8K. Por eso la línea de esa segunda métrica no tiene que ser monótona ni una frontera de Pareto para el error real.

Las líneas conectan los puntos proporcionados; el dibujo no busca presupuestos ni elige combinaciones nuevas. No se muestran bandas de incertidumbre. Los intervalos pareados se calcularán y reportarán en la tabla de factores.

El título, subtítulo y pie incluyen el conjunto, modelo, dataset, número de preguntas y secuencias, horizonte, tamaño del banco, reemplazo, semillas y convenciones de inválidas y desempate.

## Uso desde la terminal

Desde `~/RL/proyecto-RL`, con el entorno activado y la selección ya creada:

```bash
source .venv/bin/activate
python plots.py results/baselines_val.npz
```

El comando busca por defecto `results/baselines_val_seleccion.npz`, generado por:

```bash
python analisis.py results/baselines_val.npz
```

El comando de análisis se usa solo si todavía no existe esa selección: `analisis.py` no la sobrescribe. Para redibujar las figuras de una selección existente basta con ejecutar `plots.py`.

Opciones disponibles:

| Argumento | Valor predeterminado | Función |
|---|---|---|
| `resultados` | Obligatorio | NPZ fuente de la selección |
| `--seleccion` | Nombre de entrada con sufijo `_seleccion.npz` | Archivo de selección ya guardado |
| `--carpeta-figuras` | `figuras` | Directorio de los cuatro archivos gráficos |

Por ejemplo, para usar una revisión de selección y una carpeta distinta:

```bash
python plots.py results/baselines_val.npz --seleccion results/seleccion_val_revision2.npz --carpeta-figuras figuras/revision2
```

Las rutas son relativas al directorio de ejecución. La carpeta se crea si no existe. **Las figuras existentes con los mismos nombres se reemplazan; el NPZ de selección permanece intacto.**

## Archivos generados

| Archivo | Contenido |
|---|---|
| `figuras/curva_desacuerdo.png` | Desacuerdo con la referencia frente a costo, en imagen a 160 DPI |
| `figuras/curva_desacuerdo.pdf` | La misma figura en PDF |
| `figuras/curva_error_gsm8k.png` | Error frente a GSM8K contra costo, en imagen a 160 DPI |
| `figuras/curva_error_gsm8k.pdf` | La misma figura en PDF |

Los PDF permiten incorporar las figuras a la presentación o al informe. Los archivos están excluidos de Git por `.gitignore`; se regeneran desde resultados y selección.

El backend de Matplotlib es `Agg`, por lo que no se necesita una ventana gráfica en WSL y no se abre ninguna automáticamente.

## Integridad y selección congelada

La interfaz de terminal:

1. Carga la selección con `cargar_seleccion`, que valida su formato.
2. Compara el SHA-256 del NPZ de resultados con `sha256_resultados` guardado en la selección.
3. Comprueba que coincidan `familia`, `parametro`, `indices` e `idx_original`.
4. Recupera los resúmenes guardados y reconstruye las fronteras a partir de `frontera_indices` y `frontera_offsets`.
5. Dibuja sin recalcular fronteras ni pesos y sin modificar la selección.

Un archivo de resultados modificado, aunque tenga el mismo nombre, se rechaza si cambia el hash. La ruta puede cambiar siempre que los bytes sean idénticos.

La CLI actual dibuja el archivo de validación que originó la selección; no permite aplicar esa selección directamente a un archivo de prueba distinto. Ese flujo se añadirá en la evaluación final. La función de dibujo es reutilizable con datos preparados por el análisis, pero no valida hashes por sí sola: esa comprobación pertenece a `main()` o al coordinador que la llame.

`analisis.py --graficar` también puede llamar a `graficar_curvas` después de guardar una selección nueva. Para una ya existente, se utiliza la CLI de `plots.py`.

## Verificación y alcance actual

Las pruebas de [tests/test_plots.py](tests/test_plots.py) verifican los formatos exportados, que ambas métricas usen los mismos índices, que se rechacen fronteras de otra familia, que no se recalculen decisiones al dibujar y que no se altere la selección. También comprueban el rechazo de resultados cuyo hash cambió.

```bash
python -m unittest discover -s tests -v
```

Las dos figuras de validación ya están disponibles. Los mapas de parada, la tabla de factores y las visualizaciones de DP y Q-learning se incorporarán cuando estén sus resultados. Este módulo no calcula significancia estadística ni sustituye esos experimentos.
