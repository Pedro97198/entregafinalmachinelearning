Description
MACHINE LEARNING - Máster de Formación Permanente en Inteligencia Artificial y Big Data Analytics
 

Una empresa de alquiler de bicicletas acaba de ampliar el número de estaciones de bicicletas en Valencia. Las nuevas estaciones llevan solo un mes en funcionamiento pero la empresa se plantea ahora cómo irá evolucionando el tráfico en dichas estaciones en los meses venideros. Así, la tarea a realizar es la predicción con 3 horas de adelanto del número de bicicletas disponibles en las estaciones de test.

Estamos ante un problema real con al menos dos aplicaciones directas:

USUARIO: Tener una predicción con 3 horas de adelanto de las bicicletas de una estación, bien para tener disponibilidad de alquilar o bien para tener huecos libres para devolver. EMPRESA: Evitar situaciones de estaciones llenas o vacías. Planificación de movimientos de los camiones que balancean las estaciones.

Resuelto el desafío, crear una aplicación para un usuario o para la misma empresa sería inmediato y sobretodo muy útil.

Los objetivos del proyecto son los siguientes:

Usar un lenguaje para el análisis de datos y herramientas para la obtención de modelos.

Evaluar modelos.

Desarrollar metodologías/algoritmos para obtener resultados predictivos en un proyecto real (data mining aplicado).

Comprender un problema predictivo y desarrollar soluciones. Implementar dichas soluciones y refinar el proceso predictivo en una aplicación real.

Paralelamente a la evaluación de las soluciones de los participantes, quién no ha pensado alguna vez que le gustaría que le evaluaran por lo que era capaz de hacer, resolviendo un ejemplo práctico por ejemplo, no por un examen. Me parece muy atractivo que vosotros tengáis esa oportunidad con este proyecto!!

Evaluation
**Meta** El objetivo de la tarea a realizar es la predicción con 3 horas de adelanto del número de bicicletas disponibles en las estaciones de test. **Métrica** La puntuación obtenida se evaluará a partir del Error Absoluto Medio (MAE) comparando la estimación dada por el participante y la solución real. **Formato de archivo de envío** Debes enviar un archivo *csv* con solo 2 columnas (Id y predicción). La primera columna coincide con la columna "Id" de los ficheros `sample_submission*.csv` que se proporcionan. El envío mostrará un error si el formato o el número de filas/columnas no se cumple.
## Solución propuesta en Python

Se ha añadido el script `solve_challenge.py` con una estrategia híbrida por estación: entrena modelos ridge por cada estación de `deploy`, combina esa predicción con medias históricas por `weekhour` y genera `submission.csv` con el formato esperado.

### Datos utilizados
El script usa **todos los ficheros de datos del repositorio** para construir y validar la predicción:

- `trainingStations.csv`: entrenamiento principal.
- `deployStations.csv`: validación intermedia y entrenamiento final junto con training.
- `testStations.csv`: conjunto sobre el que se predice.
- `Stations_DistanceMatrix.csv`: se conserva en el repositorio como dato del reto, aunque la versión mejorada del script prioriza modelos específicos por estación con `deploy`.
- `sample_submission_with_zeros.csv`: plantilla para mantener el orden exacto de IDs en el fichero final.

### Ejecución

```bash
python solve_challenge.py
```

Salida esperada:

- Muestra MAE de referencia `training -> deploy` (modelo global) y un backtest temporal medio de los modelos por estación.
- Crea `submission.csv` con dos columnas: `Id,bikes`.
