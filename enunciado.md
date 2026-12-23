# Práctica Final 2: Métodos Avanzados de RL

## Introducción

El objetivo de esta segunda práctica es diseñar, implementar y evaluar agentes de Aprendizaje por Refuerzo avanzados sobre el mismo problema de conducción autónoma de la Práctica 1. En esta ocasión, se abandonan los métodos estrictamente tabulares para abordar el entorno mediante algoritmos basados en aproximación de funciones de valor, gradiente de política y arquitecturas Actor-Critic.

Para esta práctica se reutilizan la interfaz gráfica, el entorno, los mapas y la estructura general del proyecto de la Práctica 1. No obstante, se han introducido ligeras modificaciones en algunas clases del proyecto base para dar soporte a estas técnicas avanzadas, por lo que se debe descargar la nueva versión del proyecto y trabajar sobre ella.

## Herramientas y Entorno de Trabajo

Se mantiene exactamente el mismo entorno de trabajo que en la Práctica 1, con la siguiente novedad en cuanto a librerías:

- **MushroomRL y Stable-Baselines3 (SB3):** Para la implementación de los agentes podéis utilizar tanto MushroomRL como Stable-Baselines3, eligiendo la librería que consideréis más conveniente para cada algoritmo o para el conjunto de la práctica.

## Cambios respecto al Proyecto de la Práctica 1

Aunque el flujo de trabajo y los archivos base apenas varían (y seguís entregando únicamente vuestra implementación en alumno.py), la nueva versión del proyecto incorpora algunos cambios clave:

1. **Selección de modelos/aproximadores en el menú (MENU_AGENTES):** El menú de la aplicación ahora permite seleccionar, además de la familia y el algoritmo, el modelo o aproximador utilizado (por ejemplo, lineal o MLP). Debéis definir la estructura del diccionario MENU_AGENTES en alumno.py según los métodos y aproximadores que implementéis. Podéis encontrar un ejemplo de estructura que podéis modificar en el nuevo archivo alumno.py proporcionado.
2. **Creación de agentes:** Dado que podéis utilizar Mushroom o StableBaselines3 para crear los agentes, se ha sustituido la función crear_agente_mushroom por crear_agente. Podéis crear el agente con la librería que queráis, y en el main se gestiona todo lo necesario. La función crear_agente ahora tiene que devolver el agente, los wrappers que utiliza (a diferencia de métodos tabulares, no siempre será necesario discretizar estados o acciones), la librería utilizada ("mushroom" o "sb3"), y un diccionario con los parámetros de entrenamiento. Podéis encontrar más información y un ejemplo en alumno.py.
3. **Logger:** Vuestro logger debería funcionar tanto en MushroomRL como en StableBaselines3.
4. **Frame skip:** se ha añadido un parámetro FRAME_SKIP que podéis elegir. Si es 1, el agente "verá" todos los fotogramas. Si es 5, se saltará 4. Este parámetro puede ayudar a acelerar el aprendizaje, pero también es posible que empeore los resultados.

## Estructura del Código y Requisitos de Entrega

Los requisitos de entrega son análogos a los de la Práctica 1:

- **Código y modelos:** Toda vuestra implementación debe quedar integrada en alumno.py (podéis añadir tantas variables, clases y funciones auxiliares como necesitéis, o repartirlas en módulos propios importados desde alumno.py), junto con los ficheros de pesos de los modelos entrenados, todo ello comprimido en un archivo .zip. El proyecto debe ejecutarse sin modificar ninguno de los archivos base.
- **Memoria de la práctica:** Documento obligatorio que detalle lo implementado y analice los resultados obtenidos, siguiendo esta estructura:
  - Lista de elementos opcionales realizados.
  - Descripción del funcionamiento y justificación de los cambios o diseños realizados: función de recompensa, aproximadores y funciones de pérdida, logger, wrappers aplicados a cada método y creación de los agentes.
  - Resultados obtenidos con los diferentes métodos implementados (incluyendo los opcionales). Deben incluirse gráficas de entrenamiento, una comparativa entre algoritmos y la especificación de los mejores hiperparámetros encontrados para cada método, apoyando cada elección con datos (gráficas comparativas, tablas, etc.).
  - Cualquier otro comentario o conclusión que el alumno considere relevante.

## Tareas a Realizar y Criterios de Evaluación

### Requisitos Básicos (Calificación Máxima: 7.0)

Para superar la práctica y optar a una calificación máxima de 7.0, es necesario cumplir con los siguientes puntos:

1. **Implementación y adaptación en alumno.py:**
   - Integrar los nuevos algoritmos en crear_agente_mushroom (aunque la función se llame así, también podéis usar la implementación de StableBaselines3) y configurar el diccionario MENU_AGENTES.

     Configurar los wrappers adecuados para cada algoritmo: algunos métodos requerirán discretizar el espacio de acciones mientras que otros podrán operar directamente sobre espacios continuos.
   - Realizar las modificaciones oportunas en la función de recompensa, la arquitectura del aproximador, la función de pérdida, los loggers y las funciones auxiliares para asegurar la estabilidad del entrenamiento.
2. **Resolución del Nivel 1:**
   - Conseguir que el coche complete con éxito el primer mapa en modo reinicio (llegando a la meta de forma consistente) utilizando tres algoritmos representativos de cada paradigma:
     1. **DQN** (aproximación de funciones de valor)
     2. **REINFORCE** (gradiente de política)
     3. **PPO** (*Actor-Critic*)
   - Para cada algoritmo podéis elegir el aproximador que consideréis más conveniente (lineal, MLP, etc.), la librería preferida (MushroomRL o Stable-Baselines3) y ajustar sus hiperparámetros hasta lograr un rendimiento estable.
3. **Análisis y Comparativa:**
   - Generar gráficas comparativas del entrenamiento utilizando métricas apropiadas y evaluando el impacto de los hiperparámetros clave (tasa de aprendizaje, arquitectura de la red, tamaño de *batch*, número de rayos, etc.).
   - Comparar el comportamiento, estabilidad y eficiencia muestral de los tres algoritmos entre sí, justificando todas las decisiones de diseño adoptadas (aproximador, discretización, recompensa, librería e hiperparámetros).

### Tareas Opcionales y Avanzadas (Para alcanzar el 10.0)

Para optar a la máxima calificación, se pueden realizar mejoras opcionales como las siguientes:

- **Comparativa de aproximadores:**
  - Probar y comparar distintos aproximadores para un mismo algoritmo (por ejemplo, aproximación lineal frente a redes MLP de diferente profundidad o anchura).
- **Acciones discretas frente a acciones continuas:**
  - En los métodos que admitan ambas configuraciones (como PPO o REINFORCE), comparar el rendimiento, la suavidad de la conducción y la velocidad de convergencia entre usar acciones discretizadas y acciones continuas.
- **Comparativa entre librerías (MushroomRL vs. Stable-Baselines3):**
  - Implementar uno o varios algoritmos en ambas librerías y analizar las diferencias en rendimiento, facilidad de ajuste y tiempo de cómputo.
- **Implementación de algoritmos adicionales:**
  - Explorar e implementar otros métodos avanzados de RL, tales como **LSPI** o **SAC**, analizando su viabilidad y resultados en este entorno.
- **Generalización a múltiples niveles:**
  - Superar los niveles adicionales proporcionados con el mismo agente sin modificar la arquitectura.
  - Diseñar nuevos circuitos con un editor gráfico (como Paint o similar) y demostrar que el agente es capaz de completarlos.
  - Desarrollar un agente capaz de completar cualquier circuito sin reentrenamiento específico.
- **Optimización de la convergencia:**
  - Minimizar el tiempo de entrenamiento o el número de pasos/episodios necesarios para alcanzar la convergencia en cada método.
- **Estudios de ablación:**
  - Evaluar de forma sistemática múltiples combinaciones de hiperparámetros o componentes del algoritmo para identificar su impacto real, presentando gráficas ilustrativas.
- **Modo barrera de goma:**
  - Optimizar los algoritmos para superar los circuitos en la modalidad de barrera de goma.
  - Entrenar en una modalidad y evaluar en la otra, comparando la capacidad de adaptación.
  - Forzar errores o perturbaciones durante la evaluación y analizar cómo se recuperan los distintos algoritmos.
