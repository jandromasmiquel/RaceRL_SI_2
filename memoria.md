# Práctica Final 2: Métodos Avanzados de Aprendizaje por Refuerzo

**Autores:** Alejandro Masmiquel Casado y Vicenç García Pascual

**Asignatura:** Sistemas Inteligentes

## 1. Lista de elementos opcionales

| Elemento opcional | Qué se ha hecho | Apartado |
|---|---|---|
| Comparativa de aproximadores | Red lineal frente a MLP en DQN, REINFORCE y PPO | 3.1 |
| Generalización a varios niveles | Los agentes entrenados en el mapa 1 se prueban en los demás | 3.3 |
| Circuitos propios | Dos mapas dibujados por nosotros (`track_7.png` y `track_8.png`) | 3.3 y 3.7 |
| Estudio de ablación | Tasa de aprendizaje, tamaño del lote y número de rayos, cambiando un valor cada vez | 3.4 |
| Acciones discretas y continuas | PPO de las dos formas | 3.5 |
| Algoritmos adicionales | A2C y SAC | 3.6 |
| Agente para cualquier circuito | PPO entrenado en 6 mapas a la vez. Completa los 8, dos de ellos nuevos para él | 3.7 |
| Optimización de la convergencia | Pasos que necesita cada método y variantes que aprenden antes | 3.8 |

## 2. Funcionamiento y justificación del diseño

Toda la implementación está en `alumno.py`. No se ha modificado ningún archivo base.

### 2.1. Función de recompensa

Se mantiene la recompensa de la práctica 1, que ya enseñaba a completar los circuitos. Así, lo que cambia respecto a aquella práctica es la forma de aprender y no el objetivo.

| Evento | Recompensa | Motivo |
|---|---|---|
| Llegar a la meta | +100 | Es el objetivo |
| Chocar (modo reinicio) | −30 | Evita las colisiones |
| Chocar (modo goma) | −5 | Es más leve porque el coche puede seguir |

En los pasos normales:

```
r = 1.0 · avance − 1.0 · peligro − 1.0 · parado + 0.5 · meta_visible − 0.05
```

| Término | Cálculo | Qué consigue |
|---|---|---|
| `avance` | velocidad × espacio libre | Premia correr solo si hay sitio delante |
| `peligro` | velocidad × cercanía a las paredes (a menos de 60 px) | Enseña a frenar o girar a tiempo |
| `parado` | 1 si la velocidad es menor que 0,5 | Evita que el coche se quede quieto |
| `meta_visible` | proporción ponderada de rayos que ven la meta | Atrae al coche cuando la meta está a la vista |
| coste fijo | 0,05 por paso | Hace que llegar antes compense |

Los rayos centrales pesan más que los laterales, porque lo que hay delante es lo que más importa para decidir.

**El cambio: toda la recompensa se multiplica por 0,1.** Una tabla Q admite valores de cualquier tamaño, pero una red neuronal aprende peor si tiene que predecir números grandes, porque los errores y los gradientes también lo son. Con la escala, la meta vale +10 y el choque −3. Multiplicar todo por la misma constante positiva no cambia cuál es la mejor forma de conducir.

### 2.2. Aproximadores

En la práctica 1, cada combinación de distancias y velocidad era una fila de una tabla. Ahora una red recibe los valores continuos y calcula la salida, así que lo aprendido en un estado también sirve para otros parecidos.

La entrada son 6 números: las distancias de los 5 rayos y la velocidad. Hay dos modelos:

| Modelo | Capas ocultas | Para qué |
|---|---|---|
| **MLP** | 2 de 64 neuronas | Es el modelo principal. Puede representar decisiones no lineales |
| **Lineal** | Ninguna | Sirve para comprobar si hace falta una red con capas ocultas |

Dos capas de 64 bastan para un problema con tan pocas entradas, y permiten entrenar en pocos minutos con la CPU. La función de activación es tanh en PPO, A2C y REINFORCE, y ReLU en DQN y SAC. En los algoritmos de SB3 es la que trae la librería por defecto.

### 2.3. Funciones de pérdida

| Método | Qué aprende la red | Función de pérdida |
|---|---|---|
| **DQN** | El valor Q de cada acción | Huber entre Q(s, a) y el objetivo r + γ · máx Q(s′, a′), calculado con la red objetivo |
| **REINFORCE** | La probabilidad de cada acción, y V(s) como línea base | Política: −log π(a\|s) · ventaja. Línea base: error cuadrático entre V(s) y el retorno |
| **PPO** | La política (actor) y V(s) (crítico) | Pérdida recortada de la política + 0,5 · error cuadrático del crítico − 0,01 · entropía |
| **A2C** | Lo mismo que PPO | Igual, pero sin recortar la pérdida de la política |
| **SAC** | La política y dos redes Q | Error cuadrático de las redes Q. La política maximiza el valor y la entropía |

- En **DQN**, la pérdida de Huber hace que un error muy grande no provoque un cambio brusco en la red.
- En **PPO**, el recorte limita cuánto puede cambiar la política en cada actualización.
- La **entropía** premia seguir explorando. Hace un papel parecido al de ε en DQN.

En los métodos de SB3 usamos las pérdidas de la librería. La de REINFORCE la implementamos nosotros (apartado 2.6).

### 2.4. Logger

`LoggerEntrenamiento` funciona igual con las dos librerías, porque `main.py` le entrega en ambos casos la misma tupla `(s, a, r, s', absorbing, last)`. La única diferencia es que SB3 trabaja con números de NumPy y MushroomRL con tensores, y se resuelve convirtiendo los valores con `float()` y `bool()`.

- **Guarda un CSV** con una fila por episodio: pasos, recompensa, si llegó a la meta y paso global. De ahí salen las curvas de esta memoria.
- **Muestra un resumen** por consola cada 5.000 pasos.

La victoria se detecta cuando el episodio termina con una recompensa mayor que 5, algo que solo ocurre al llegar a la meta.

### 2.5. Wrappers

| Método | `NormalizarObservacionWrapper` | `DiscreteActionWrapper` |
|---|---|---|
| DQN | Sí | Sí |
| REINFORCE | Sí | Sí |
| PPO | Sí | Sí |
| A2C | Sí | Sí |
| PPO (continuo) | Sí | No |
| SAC | Sí | No |

**`NormalizarObservacionWrapper`** divide cada distancia por el alcance máximo del sensor y la velocidad por su máximo. Los rayos quedan entre 0 y 1, y la velocidad entre −1 y 1. Sin esto, los rayos llegarían a la red con valores mucho mayores que la velocidad y tendrían más peso solo por su escala. **No discretiza nada:** a diferencia de la práctica 1, el estado sigue siendo continuo.

**`DiscreteActionWrapper`** ofrece las mismas 6 acciones que en la práctica 1:

| Acción | Aceleración | Giro |
|---|---|---|
| Acelerar recto | 1 | 0 |
| Acelerar girando a la izquierda | 1 | −1 |
| Acelerar girando a la derecha | 1 | 1 |
| Soltar gas y girar a la izquierda | 0 | −1 |
| Soltar gas y girar a la derecha | 0 | 1 |
| Frenar | −1 | 0 |

DQN lo necesita, porque calcula un valor para cada acción y eso exige un número finito. REINFORCE, PPO y A2C podrían usar acciones continuas, pero en los tres métodos obligatorios usamos las mismas acciones para que la comparación sea justa. SAC, en la versión de SB3, solo admite acciones continuas.

### 2.6. Creación de los agentes

`MENU_AGENTES` agrupa los métodos en las tres familias del enunciado (aproximación de valor, gradiente de política y Actor-Critic), y todos se pueden usar con MLP o con red lineal. `crear_agente` elige los wrappers y la red según el menú, y devuelve el agente, los wrappers, la librería y los parámetros de entrenamiento.

| Método | Librería | Motivo |
|---|---|---|
| DQN, PPO, A2C y SAC | Stable-Baselines3 | Los trae implementados y comparten la misma interfaz, así que se crean con el mismo código |
| REINFORCE | MushroomRL, con una clase propia | SB3 no incluye REINFORCE |

**REINFORCE.** MushroomRL sí lo incluye, pero necesita una función (`diff_log`) que su política por red para acciones discretas no tiene. Por eso creamos `ReinforceLineaBase`, que hereda de `Agent` y aprende así cada 5 episodios:

1. Calcula **G**, la recompensa descontada desde cada paso hasta el final del episodio.
2. Calcula la **ventaja**, G − V(s): si fue mejor o peor de lo que se esperaba en ese estado.
3. Aumenta la probabilidad de las acciones con ventaja positiva y reduce la de las demás.
4. Entrena la línea base para que V(s) prediga mejor G.

Usamos la variante con línea base porque es la que aparece en la plantilla de la práctica. Su objetivo es reducir la varianza: sin ella, en un estado fácil casi todas las acciones obtienen un G alto y se refuerzan, aunque alguna sea mala. No es un Actor-Critic como PPO, porque usa el retorno real del episodio completo y V(s) solo se resta.

**DQN guarda su mejor red.** Durante el entrenamiento, DQN aprende el circuito y a veces empeora después (se ve en la gráfica del apartado 3.1), y `main.py` guarda la red del último paso. `GuardarMejorCallback` lo evalúa cada 10.000 pasos en un entorno aparte y, al terminar, recupera la mejor. Los demás métodos conservan la última red.

**Otras decisiones comunes**

- **γ = 0,99**, el mismo valor que en la práctica 1. La meta está a más de 260 pasos y hace falta tener en cuenta el futuro lejano.
- **`FRAME_SKIP` = 1**, porque con la ventana abierta el entorno siempre simula un fotograma por acción. Así se entrena en las mismas condiciones en que se evalúa.
- **CPU en lugar de GPU**, porque con redes tan pequeñas la GPU no compensa.

### 2.7. Por qué hemos añadido un notebook

El enunciado no lo pide, pero hemos hecho los experimentos en `experimentos.ipynb`. La práctica exige comparar algoritmos, hiperparámetros y aproximadores con datos, y son 83 entrenamientos. Lanzarlos uno a uno desde el menú sería lento, y además cada modelo nuevo sobrescribiría al anterior del mismo método.

- **No duplica la implementación:** usa `crear_agente` y la función de entrenamiento de `main.py`. Solo cambia en memoria los valores que se estudian.
- **Todo queda registrado:** cada entrenamiento tiene su carpeta en `experimentos/`, con la configuración, el registro, el modelo y las pruebas.
- **Se puede repetir:** al ejecutarlo de nuevo carga lo ya entrenado y solo calcula lo que falte.
- **Los resultados se ven juntos:** cada tabla y cada gráfica está al lado del código que la genera.

El notebook es un **complemento**: contiene las pruebas, mientras que esta memoria explica las decisiones y analiza los resultados. La práctica funciona sin él, solo con `alumno.py` y los modelos.

## 3. Resultados

**Cómo se entrena.** 200.000 pasos en modo reinicio y, salvo en el apartado 3.7, solo en el mapa 1. Cada entrenamiento se repite con 3 semillas, es decir, 3 intentos en los que solo cambia el azar.

**Cómo se prueba.** Hay dos tipos de prueba:

- **Sin azar:** el agente elige siempre su mejor acción. El recorrido es siempre el mismo, así que basta un episodio por mapa.
- **Con azar:** un 5 % de las acciones son aleatorias, con 30 intentos por mapa. Mide si el agente sabe recuperarse de un error.

**De cuántos intentos sale cada porcentaje.** Los de éxito con azar juntan las 3 semillas:

| Porcentaje | Intentos |
|---|---|
| Un mapa | 90 (3 semillas × 30) |
| Mapas 2 a 8 | 630 (3 semillas × 7 mapas × 30) |
| Una sola semilla en un mapa («peor semilla») | 30 |

En el apartado 3.7, los agentes entrenados en 6 mapas tienen una sola semilla, así que son 30 intentos por mapa.

### 3.1. Nivel 1 y comparativa de aproximadores

| Algoritmo | Modelo | Semillas que llegan sin azar | Éxito con azar | Peor semilla | Pasos hasta la meta (sin azar) |
|---|---|---|---|---|---|
| **PPO** | MLP | **3 de 3** | 99 % | 97 % | 267 |
| **DQN** | MLP | **3 de 3** | 97 % | 90 % | 344 |
| **REINFORCE** | MLP | **3 de 3** | 100 % | 100 % | 267 |
| PPO | Lineal | 2 de 3 | 67 % | 0 % | 472 |
| DQN | Lineal | 2 de 3 | 37 % | 7 % | 404 |
| REINFORCE | Lineal | 0 de 3 | 0 % | 0 % | – |

![Curvas de aprendizaje en el nivel 1](experimentos/1_nivel1.png)

*Línea gruesa: media. Líneas finas: cada semilla. Las curvas incluyen la exploración, por lo que pueden quedar por debajo de la tabla.*

**Con MLP, los tres algoritmos superan el Nivel 1 de forma consistente**, con las 3 semillas y también con acciones al azar.

**La red lineal no es fiable.** Con ella, la puntuación de cada acción es una suma ponderada de las distancias y la velocidad, y no puede expresar combinaciones como «gira si hay pared delante, pero solo si hay hueco a la derecha». Algunas semillas encuentran una solución que funciona, pero tardan más en llegar a la meta y otras no lo consiguen. Por eso elegimos el MLP para todo lo demás.

### 3.2. Comparativa entre los tres algoritmos

Todos con MLP:

| | PPO | DQN | REINFORCE |
|---|---|---|---|
| **Eficiencia muestral** (pasos hasta converger) | **32.000** | 54.000 | 72.000 |
| **Tiempo de entrenamiento** | 5,4 min | 4,5 min | **2,0 min** |
| **Estabilidad al entrenar** | Alta, con alguna caída breve | Baja, con caídas grandes | Alta una vez que aprende |
| **Éxito con azar en el mapa 1** | 99 % | 97 % | **100 %** |
| **Éxito con azar en los mapas 2 a 8** | 89 % | 43 % | **90 %** |

*Los tiempos son orientativos, porque se entrenaban varios agentes a la vez.*

- **PPO es el más equilibrado:** es el que necesita menos pasos y acaba estable. Reutiliza 10 veces los datos de cada tanda, y el recorte evita que un mal cambio estropee lo aprendido.
- **DQN es el más irregular.** Aprende con objetivos calculados por su propia red, que cambian mientras entrena, y un cambio pequeño en los valores Q puede cambiar qué acción es la mejor. Guardar la mejor red compensa este problema, pero no lo elimina.
- **REINFORCE necesita más pasos**, porque usa cada episodio una sola vez y tiene que esperar a que termine. A cambio, sus actualizaciones son sencillas y es el que menos tarda en minutos.

### 3.3. Generalización a otros mapas

Los agentes del apartado 3.1, **entrenados solo en el mapa 1**, conducen en los demás mapas sin volver a entrenar. Los mapas 7 y 8 los dibujamos nosotros.

![Éxito en cada mapa](experimentos/2_generalizacion.png)

*Éxito con azar. Entre paréntesis, cuántas de las 3 semillas llegan sin azar.*

- **PPO y REINFORCE generalizan bien:** sin azar completan 20 y 19 de los 21 casos (7 mapas × 3 semillas), incluidos los dos circuitos propios.
- **DQN generaliza peor:** completa 8 de 21, aunque en el mapa 1 rinde casi igual que los otros. Superar el mapa de entrenamiento no garantiza conducir bien en otros.
- **Los mapas 4 y 5 son los que más cuestan a PPO y REINFORCE.** Tienen giros de 180° muy cerrados alrededor de paredes finas, y en el mapa 1 no hay paredes así.

La generalización es posible porque el agente no sabe en qué mapa está ni en qué posición. Solo ve distancias y su velocidad, así que lo aprendido en una curva sirve para otras parecidas.

![Recorridos en los circuitos propios](experimentos/2_recorridos.png)

### 3.4. Hiperparámetros

Los valores de partida se eligieron con unas pruebas previas en el mapa 1. Después cambiamos **un solo valor cada vez** y repetimos el entrenamiento con 3 semillas. En REINFORCE, el lote son los episodios que se usan en cada actualización.

![Efecto de cada hiperparámetro](experimentos/3_hiperparametros.png)

Cada casilla muestra el éxito con azar en el mapa 1, el éxito con azar en los mapas 2 a 8 y los pasos hasta converger:

| Cambio | PPO | DQN | REINFORCE |
|---|---|---|---|
| **Valores base** | 99 % · 89 % · 32.000 | 97 % · 43 % · 54.000 | 100 % · 90 % · 72.000 |
| Tasa menor | 100 % · 80 % · 41.000 | 97 % · 44 % · 50.000 | 100 % · 92 % · 132.000 (2 de 3) |
| Tasa mayor | 99 % · **99 %** · **23.000** | 99 % · **58 %** · 64.000 | 100 % · 94 % · **48.000** |
| Lote menor | 100 % · 88 % · 25.000 | 97 % · 47 % · 59.000 | 99 % · 94 % · 63.000 |
| Lote mayor | 97 % · 94 % · 45.000 | 99 % · 53 % · 59.000 | 100 % · 89 % · 94.000 |
| 3 rayos | **0 %** · 0 % · no converge | 94 % · 25 % · 176.000 (1 de 3) | **0 %** · 0 % · no converge |
| 7 rayos | 99 % · 98 % · 25.000 | 100 % · 28 % · 55.000 | 100 % · 94 % · 64.000 |

*Entre paréntesis, cuántas semillas convergen cuando no lo hacen todas.*

| | PPO | DQN | REINFORCE |
|---|---|---|---|
| Tasa (menor / **base** / mayor) | 1e-4 / **3e-4** / 1e-3 | 1e-4 / **5e-4** / 1e-3 | 1e-3 / **3e-3** / 1e-2 |
| Lote (menor / **base** / mayor) | 32 / **64** / 256 | 32 / **64** / 128 | 2 / **5** / 10 episodios |

- **El número de rayos es lo más importante.** Con 3 rayos el coche solo mira al frente y a los lados (−90°, 0° y 90°), sin diagonales, y PPO y REINFORCE no llegan nunca. DQN sí llega, pero tarda unos 1.370 pasos en vez de 344. Con 5 rayos se añaden las diagonales y ya es suficiente.
- **La tasa y el lote apenas cambian el éxito final en el mapa 1**, que siempre queda entre el 97 % y el 100 %. Sí cambian la velocidad: una tasa mayor adelanta la convergencia de PPO y REINFORCE.

**Mejores hiperparámetros**

| | Valores usados | Mejor valor encontrado en la ablación |
|---|---|---|
| **PPO** | Tasa 3e-4, lote 64, 2.048 pasos por tanda, 10 épocas, λ = 0,95, recorte 0,2, entropía 0,01, 5 rayos | **Tasa 1e-3:** mismo éxito en el mapa 1, mejor en los demás y converge antes |
| **DQN** | Tasa 5e-4, lote 64, memoria de 100.000, red objetivo cada 1.000 pasos, ε de 1 a 0,05 en el primer 30 %, 5 rayos | **Tasa 1e-3:** algo más de éxito y generaliza mejor, aunque converge más tarde |
| **REINFORCE** | Tasa 3e-3 (línea base 1e-3), 5 episodios por actualización, 5 rayos | **Tasa 1e-2:** mismo éxito en el mapa 1 y converge antes |

Mantuvimos los valores de partida en el resto de experimentos porque ya superan el Nivel 1 con las 3 semillas, y porque las diferencias de éxito en el mapa 1 son de 2 o 3 puntos, demasiado pequeñas para ser concluyentes con 3 semillas. Si hubiera que seguir mejorando los agentes, empezaríamos por la tasa mayor.

### 3.5. Acciones discretas y continuas

El mismo PPO, con los mismos hiperparámetros. La suavidad se mide con el cambio medio del giro entre un paso y el siguiente: 0 es el volante quieto y 2, ir de un extremo al otro.

| | Discretas | Continuas |
|---|---|---|
| Semillas que llegan sin azar | **3 de 3** | 2 de 3 |
| Éxito con azar, mapa 1 | **99 %** | 67 % |
| Éxito con azar, mapas 2 a 8 | **89 %** | 48 % |
| Pasos hasta la meta | 267 | 266 |
| Cambio medio del giro | 0,82 | **0,49** |
| Pasos hasta converger | **32.000** | 39.000 (solo las 2 que aprenden) |

![Comparación de acciones discretas y continuas](experimentos/4_acciones.png)

- **Las continuas conducen de forma más suave.** Con las discretas solo se puede girar a tope o nada, así que el coche corrige con volantazos.
- **Las discretas son más fiables.** Una de las semillas continuas no llegó nunca a la meta: al final del entrenamiento seguía chocando hacia el paso 120. Elegir entre 6 acciones es más sencillo que ajustar dos valores continuos.

Por eso el PPO principal usa acciones discretas.

### 3.6. Algoritmos adicionales: A2C y SAC

- **A2C** es un Actor-Critic como PPO, pero actualiza cada 5 pasos y no limita cuánto cambia la política. Sirve para ver qué aportan esas diferencias.
- **SAC** es un Actor-Critic que reutiliza experiencias pasadas, como DQN, y trabaja con acciones continuas.

| | Semillas sin azar | Éxito con azar, mapa 1 | Éxito con azar, mapas 2 a 8 | Pasos hasta la meta | Pasos hasta converger |
|---|---|---|---|---|---|
| PPO (referencia) | 3 de 3 | 99 % | 89 % | 267 | 32.000 |
| **A2C** | 3 de 3 | 100 % | **99 %** | 269 | **18.000** |
| **SAC** | 3 de 3 | 100 % | 78 % | 636 | 139.000 |

![Curvas de los algoritmos adicionales](experimentos/5_algoritmos_adicionales.png)

- **Los dos son viables en este entorno**, porque superan el mapa 1 con las 3 semillas.
- **A2C** es el que antes aprende, probablemente porque actualiza mucho más a menudo que PPO, que espera a reunir 2.048 pasos. A cambio, al final del entrenamiento queda algo por debajo de PPO.
- **SAC** tarda mucho más en aprender, aunque después es muy estable. Conduce despacio, con más del doble de pasos hasta la meta. Aun así, con acciones continuas es más fiable que PPO, porque aprenden las 3 semillas.

No ajustamos los hiperparámetros de ninguno de los dos, así que SAC en particular podría mejorar.

### 3.7. Un agente para cualquier circuito

Aquí entrenamos en los **mapas 1 a 6 a la vez**: cada episodio empieza en el mapa siguiente. Los pasos, la red y los hiperparámetros no cambian. Probamos los dos algoritmos que antes aprenden, PPO y A2C, y los evaluamos en los 8 mapas. El 7 y el 8 no se usan al entrenar.

En los agentes entrenados en 6 mapas, cada porcentaje con azar sale de 30 intentos por mapa, y el de sin azar, de 8 (uno por mapa). En los entrenados solo en el mapa 1 son 90 y 24, porque se juntan las 3 semillas.

| Algoritmo | Entrenado en | Sin azar, 8 mapas | Con azar: mapa 4 | Con azar: mapa 5 | Con azar: mapas 7 y 8 |
|---|---|---|---|---|---|
| PPO | Solo mapa 1 | 96 % | 68 % | 72 % | 93 % y 96 % |
| **PPO** | **Mapas 1 a 6** | **100 %** | **100 %** | **100 %** | **100 % y 100 %** |
| A2C | Solo mapa 1 | 100 % | 99 % | 100 % | 99 % y 98 % |
| A2C | Mapas 1 a 6 | 88 % | 100 % | 87 % | 100 % y 100 % |

![Recorridos de PPO en los 8 mapas](experimentos/7_todos_los_mapas.png)

- **PPO completa los 8 mapas en todas las pruebas** (8 de 8 sin azar y 240 de 240 con azar), incluidos los dos que no había visto. Lo consigue con los mismos 200.000 pasos, así que la mejora se debe a la variedad de circuitos y no a entrenar más.
- **A2C no mejora.** Ya era muy bueno entrenando solo en el mapa 1 y, al entrenar en los 6, falla el mapa 5 sin azar. Una explicación posible es que, al aprender de muy pocos pasos cada vez y sin límite en los cambios, le afecta más ir cambiando de circuito.

Por eso elegimos PPO, y este es el modelo que se entrega en `models/`. En este apartado cada agente se entrenó una sola vez. Completar 8 mapas no demuestra que pueda con cualquier circuito imaginable, pero indica que ha aprendido a conducir y no un recorrido concreto.

### 3.8. Convergencia

Consideramos que un entrenamiento converge en el primer paso en que llega a la meta en al menos el 80 % de los últimos 20 episodios.

![Pasos hasta converger](experimentos/6_convergencia.png)

| Algoritmo (MLP) | Semillas que convergen | Pasos | Minutos de entrenamiento |
|---|---|---|---|
| **A2C** | 3 de 3 | **18.000** | 3,8 |
| **PPO** | 3 de 3 | 32.000 | 5,4 |
| PPO (continuo) | 2 de 3 | 39.000 | 2,4 |
| **DQN** | 3 de 3 | 54.000 | 4,5 |
| **REINFORCE** | 3 de 3 | 72.000 | **2,0** |
| **SAC** | 3 de 3 | 139.000 | 5,9 |

*Los minutos son los del entrenamiento completo de 200.000 pasos y son orientativos, porque se entrenaban varios agentes a la vez.*

**¿Se puede aprender antes?** La variante más rápida de cada algoritmo, entre las que convergen con las 3 semillas:

| Algoritmo | Cambio | Pasos: antes → después | Éxito en el mapa 1 |
|---|---|---|---|
| PPO | Tasa 1e-3 | 32.000 → **23.000** | 99 % → 99 % |
| REINFORCE | Tasa 1e-2 | 72.000 → **48.000** | 100 % → 100 % |
| DQN | Tasa 1e-4 | 54.000 → 50.000 | 97 % → 97 % |

- **En PPO y REINFORCE basta con subir la tasa** para ahorrar entre un cuarto y un tercio de los pasos sin perder éxito.
- **En DQN la mejora es mínima.** Durante los primeros 60.000 pasos todavía elige muchas acciones al azar, y eso limita cuánto se puede adelantar.
- **Con la red lineal casi nunca hay convergencia:** solo en 1 de los 9 entrenamientos, de DQN y con 162.000 pasos.

## 4. Otros comentarios

### 4.1. Limitaciones

- **3 semillas por experimento.** Permiten ver tendencias, pero no confirmar diferencias pequeñas.
- **La ablación cambia un valor cada vez.** No muestra cómo se afectan los hiperparámetros entre sí.
- **DQN tiene una ventaja en la comparación:** guarda su mejor red y los demás, la última. Aun así, es el que peor generaliza de los tres.
- **Los modelos dependen de los rayos.** Todos se entrenaron con `NUM_RAYOS = 5` y no funcionan si se cambia ese valor.
- **No hemos estudiado** el modo barrera de goma ni la comparativa entre librerías.

### 4.2. Conclusiones

1. **DQN, REINFORCE y PPO superan el Nivel 1** con las 3 semillas usando un MLP.
2. **PPO es la mejor opción de los tres:** aprende con menos pasos, es estable y, entrenado en 6 mapas, completa los 8.
3. **Rendir bien en un mapa no basta para juzgar un agente.** DQN casi iguala a los demás en el mapa 1, pero generaliza mucho peor.
4. **Lo que el agente ve importa más que ajustar el algoritmo.** Quitar las diagonales impide aprender a PPO y REINFORCE, mientras que cambiar la tasa o el lote apenas afecta al resultado final.
5. **Entrenar en circuitos variados mejoró la generalización de PPO** sin necesidad de más pasos.
