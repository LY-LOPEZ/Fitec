# FITEC
<img width="1585" height="978" alt="image" src="https://github.com/user-attachments/assets/29067eca-1958-4e33-bc53-2f749075c220" />


Aplicación de escritorio para Windows creada para la materia de **Simulación de Sistemas**. FITEC permite explorar distribuciones de probabilidad, visualizar qué valores incluye un evento y generar muestras reproducibles. El flujo de trabajo se inspira en EasyFit y la base de cálculo proviene de Probviz.

<p align="center">
  <img src="probviz/assets/fitec.png" alt="Logotipo de FITEC con un dado" width="440">
</p>

## Qué puedes hacer

| Sección | Funciones |
| --- | --- |
| **Ajustar distribuciones** | Importa CSV, TSV o libros de Excel. Crea y edita columnas, consulta estadística descriptiva, ajusta una columna o todas las válidas y utiliza el modelo elegido para calcular probabilidades, cuantiles o simular una fila. |
| **Distribuciones** | Elige un modelo, edita sus parámetros y alterna entre densidad, masa y acumulada. Consulta probabilidades de cola, de intervalo y de valores exactos para modelos discretos. Puedes mover los límites sobre la gráfica y ver la zona o las barras incluidas. |
| **Números aleatorios** | Genera una muestra indicando la distribución, la cantidad y la semilla. Consulta sus valores en la tabla o en la gráfica, cópialos o guárdalos en CSV. Al generar una muestra Normal, el histograma también muestra la curva teórica. |
| **Asistente FITEC** | Interpreta ejercicios compatibles con la guía local, explica el cálculo actual y enseña el método congruencial lineal mixto paso a paso. Las consultas en línea son opcionales y requieren una clave API de un proyecto en OpenAI Platform. |
| **Simulador de filas** | Compara dos filas con las mismas llegadas y el mismo tiempo medio de atención. En **Modelo elegido → Usar en simulación** puedes usar un ajuste con duraciones en minutos como escenario de atención. |

El botón de luna junto a **Ayuda** activa el tema Noche. El sol vuelve al tema Día. En Noche, FITEC usa ejes claros, turquesa para la distribución y ámbar para las referencias teóricas de las muestras.

## Analizar datos de varias columnas

Desde **Ajustar distribuciones → Datos**, pulsa **Añadir columna** para crear variables. **Importar datos** admite CSV, TSV y libros `.xlsx` o `.xlsm`, con una tabla por hoja. FITEC lee los valores de las fórmulas guardados en el libro. En Windows, **Archivo → Importar selección de Excel…** lee el rango que tengas seleccionado en Excel de escritorio.

En **Estadística** puedes revisar los valores numéricos, celdas vacías, texto, media, mediana, cuartiles y dispersión muestral de cada columna. **Ajustar todas** analiza cada columna con sus propios datos. En **Ajustes**, alterna entre KS, Anderson–Darling y chi-cuadrado y utiliza las vistas de histograma, acumulada, P–P, Q–Q y diferencia acumulada.

**Archivo → Exportar proyecto a Excel…** guarda las tablas, la estadística descriptiva y los ajustes en un libro nuevo. También puedes generar una muestra desde **Modelo elegido** y guardarla en Excel.

Desde **Archivo** puedes guardar un proyecto `.fitec` con sus parámetros y la muestra, y abrirlo más adelante.

## Distribuciones

- **Continuas.** Uniforme, Exponencial, Erlang, Normal, Chi-cuadrado, t de Student, F de Fisher, Beta, Gamma, Weibull, Lognormal y Cauchy.
- **Discretas.** Geométrica, Geométrica (ensayos), Binomial negativa, Binomial, Poisson, Uniforme discreta e Hipergeométrica.
- **Empírica.** Pega una columna de observaciones para obtener la distribución acumulada y calcular probabilidades a partir de esos datos.

## Ejecutar en Windows

Si ya tienes una copia de **`FITEC.exe`**, ábrela con doble clic. Para generar el ejecutable desde el código, instala **Python 3.10 o superior**, abre PowerShell en la raíz del repositorio y ejecuta:

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

El script instala las dependencias en un entorno virtual y genera **`dist\versionN\FITEC.exe`** en la siguiente carpeta numerada. La instalación de dependencias requiere conexión a Internet.

También puedes ejecutar la aplicación desde el código:

```powershell
python -m pip install -e ".[desktop]"
python desktop_app.py
```

## Ejemplos para probar

| Distribución | Parámetros | Evento | Resultado esperado |
| --- | --- | --- | --- |
| Normal | μ = 0, σ = 1 | P(−1 ≤ X ≤ 1) | 68,27 % |
| Exponencial | λ = 0,2 | P(X ≤ 5) | 63,21 % |
| Binomial | n = 3, p = 0,5 | P(1 ≤ X ≤ 2) | 75,00 % |

Para repetir una muestra, conserva la distribución, los parámetros, la cantidad y la semilla.

## Desarrollo

- [desktop_app.py](desktop_app.py) contiene el explorador y la gráfica de probabilidades.
- [fitec_tools.py](fitec_tools.py) contiene la ventana principal y el generador de muestras.
- [fitec_assistant.py](fitec_assistant.py) y [fitec_tutor.py](fitec_tutor.py) contienen el asistente y la guía de ejercicios.
- [design/render_fitec_header.py](design/render_fitec_header.py) permite reproducir en Blender la campana 3D de la cabecera.
- La [documentación de Probviz](docs/index.md) describe la API de Python y la aplicación web del proyecto original.

El próximo trabajo previsto es refinar los controles y las transiciones, comenzando por la pantalla de la distribución Normal y verificando el diseño en una pantalla de 1366 × 768.

## Licencia

FITEC es una adaptación de **Probviz**, creado por Sanskar Pan y sus colaboradores. El repositorio conserva la licencia MIT y los créditos originales. [Licencia MIT](LICENSE) · [Probviz](https://github.com/sanskarpan/probviz) · [Cómo citar](CITATION.cff)
