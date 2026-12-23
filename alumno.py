import os

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from mushroom_rl.core import Agent
from mushroom_rl.policy import BoltzmannTorchPolicy
from stable_baselines3 import A2C, DQN, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback

from config import *

# ==========================================
# CONSTANTES OBLIGATORIAS
# ==========================================
NUMERO_STEPS = 200_000          # Número total de pasos que se ejecutarán en el entrenamiento
NUM_RAYOS = 5                   # Número de rayos que se usarán para detectar obstáculos
FRECUENCIA_LOG_PASOS = 5_000    # Frecuencia con la que se escribirá en el log
MAX_PASOS_POR_EPISODIO = 2_000  # Número máximo de pasos por episodio antes de truncar
FRAME_SKIP = 1                  # Con ventana siempre vale 1: así se entrena igual que se evalúa

SEMILLA = 0                     # Cambiadla para repetir un entrenamiento con otra semilla

# ==========================================
# MENÚ DE AGENTES (solo lo que ya está implementado)
# ==========================================
MENU_AGENTES = {
    "Aproximación de Funciones de Valor": {
        "métodos": ["DQN"],
        "modelos": ["MLP", "Lineal"]
    },
    "Gradiente de Política": {
        "métodos": ["REINFORCE (con línea base)"],
        "modelos": ["MLP", "Lineal"]
    },
    "Actor-Critic": {
        "métodos": ["PPO", "PPO (continuo)", "A2C", "SAC"],
        "modelos": ["MLP", "Lineal"]
    }
}

# Neuronas de cada capa oculta. Sin capas ocultas, la red es una función lineal.
ARQUITECTURAS = {
    "MLP": [64, 64],
    "Lineal": [],
}

# ==========================================
# HIPERPARÁMETROS DE CADA MÉTODO
# ==========================================
HIPERPARAMETROS = {
    "DQN": dict(
        learning_rate=5e-4,
        buffer_size=100_000,          # transiciones que recuerda (las más viejas se borran)
        learning_starts=5_000,        # pasos al azar para llenar la memoria antes de aprender
        batch_size=64,                # transiciones que repasa en cada actualización
        train_freq=4,                 # una actualización cada 4 pasos
        gradient_steps=1,
        target_update_interval=1_000, # cada cuántos pasos se copia la red a la red objetivo
        exploration_initial_eps=1.0,  # ε empieza en 1 (todo al azar)...
        exploration_final_eps=0.05,   # ...y baja hasta 0.05...
        exploration_fraction=0.3,     # ...durante el primer 30 % del entrenamiento
    ),
    "REINFORCE (con línea base)": dict(
        lr_politica=3e-3,
        lr_base=1e-3,
        episodios_por_actualizacion=5,
    ),
    "PPO": dict(
        learning_rate=3e-4,
        n_steps=2048,       # pasos que conduce antes de cada actualización
        batch_size=64,      # tamaño de los trozos en que reparte esos pasos
        n_epochs=10,        # veces que repasa esos mismos pasos
        gae_lambda=0.95,    # mismo papel que la λ de SARSA(λ), pero para la ventaja
        clip_range=0.2,     # cuánto puede cambiar la política en cada actualización
        ent_coef=0.01,      # premio por seguir explorando (hace el papel de ε)
    ),
    "A2C": dict(
        learning_rate=7e-4,
        n_steps=5,          # aprende cada muy pocos pasos y sin el límite de PPO
        ent_coef=0.01,
    ),
    "SAC": dict(
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=5_000,
        batch_size=64,
        train_freq=4,
        gradient_steps=1,
    ),
}
HIPERPARAMETROS["PPO (continuo)"] = dict(HIPERPARAMETROS["PPO"])   # solo cambian las acciones

# ==========================================
# RECOMPENSA (la misma que en la práctica 1, pero escalada)
# ==========================================
# Las redes aprenden peor con objetivos grandes: con 0.1, la meta vale +10 y chocar -3.
# Multiplicar todo por la misma constante no cambia cuál es la mejor forma de conducir.
ESCALA_RECOMPENSA = 0.1

# --- Eventos ---
RECOMPENSA_META = 100.0
CASTIGO_CHOQUE = -30.0       # modo reinicio
CASTIGO_CHOQUE_GOMA = -5.0   # modo goma: puede seguir conduciendo
COSTE_POR_PASO = 0.05        # para que llegar antes compense

# --- Pesos de cada término ---
W_AVANCE = 1.0       # premio por ir rápido CON espacio delante
W_PELIGRO = 1.0      # castigo por ir rápido HACIA una pared
W_PARADO = 1.0       # castigo por estar parado
W_META = 0.5         # premio por ver la meta (más si la ve el rayo central)
UMBRAL_PARADO = 0.5  # por debajo de esta velocidad se considera parado
UMBRAL_CERCA = 60.0  # px: a partir de aquí una pared empieza a contar como peligro

# Ángulo de cada rayo (igual que los calcula environment.py) y su importancia:
# el central pesa mucho y los laterales poco. Los pesos suman 1.
def calcular_pesos_rayos(num_rayos):
    angulos = np.array(list(range(-90, 90 + 1, 180 // (num_rayos - 1))), dtype=np.float32)
    pesos = 0.2 + 0.8 * np.cos(np.radians(angulos))
    return pesos / pesos.sum()

PESOS_RAYOS = calcular_pesos_rayos(NUM_RAYOS)


def funcion_recompensa(coche, modo_reinicio):
    """
    Calcula la recompensa del agente basada en el estado del coche.
    Args:
        coche: Objeto CocheRL con información del estado (x, y, velocidad, choque, ha_ganado, sensores...).
        modo_reinicio: Si es True, el agente se reinicia al chocar.
                       Si es False, el agente rebota en la valla (barrera de goma).
    Returns:
        float: Recompensa escalar.
    """
    if coche.ha_ganado:
        r = RECOMPENSA_META
    elif coche.choque:
        r = CASTIGO_CHOQUE if modo_reinicio else CASTIGO_CHOQUE_GOMA
    else:
        r = recompensa_conduccion(coche) - COSTE_POR_PASO
    return float(r * ESCALA_RECOMPENSA)


def recompensa_conduccion(coche):
    """Recompensa de los pasos normales (sin meta ni choque)."""
    sensores = np.asarray(coche.sensores, dtype=np.float32)
    metas = np.asarray(coche.metas_detectadas, dtype=np.float32)

    v = max(coche.velocidad, 0.0) / VELOCIDAD_MAXIMA   # la marcha atrás no suma
    espacio = np.sum(PESOS_RAYOS * sensores / DISTANCIA_MAX_SENSOR)
    cercania = np.sum(PESOS_RAYOS * np.clip(1.0 - sensores / UMBRAL_CERCA, 0.0, 1.0))
    parado = 1.0 if abs(coche.velocidad) < UMBRAL_PARADO else 0.0
    ve_meta = np.sum(PESOS_RAYOS * metas)

    return (W_AVANCE * v * espacio
            - W_PELIGRO * v * cercania
            - W_PARADO * parado
            + W_META * ve_meta)


# ==========================================
# LOGGER
# ==========================================
class LoggerEntrenamiento:
    def __init__(self, agente, log_file):
        """
        Escribe un CSV (una fila por episodio) junto al .txt que crea main.py.
        """
        self.agente = agente
        self.ruta_csv = os.path.splitext(log_file)[0] + ".csv"
        with open(self.ruta_csv, "w", encoding="utf-8") as f:
            f.write("episodio,pasos,recompensa,victoria,paso_global\n")

        self.paso_global = 0
        self.episodio = 0
        self.pasos_episodio = 0
        self.recompensa_episodio = 0.0
        self.ultimas_victorias = []   # para el resumen por consola
        self.ultimas_recompensas = []

    def __call__(self, sample):
        """
        Se llama después de cada paso de entrenamiento.
        Args:
            sample: tupla (s, a, r, s', absorbing, last)
        """
        # float() sirve tanto para números de numpy (SB3) como para tensores (MushroomRL)
        r, absorbing, last = float(sample[2]), bool(sample[4]), bool(sample[5])

        self.paso_global += 1
        self.pasos_episodio += 1
        self.recompensa_episodio += r

        if last:
            self.episodio += 1
            # Solo la meta da una recompensa tan alta en un único paso
            victoria = int(absorbing and r > 0.5 * RECOMPENSA_META * ESCALA_RECOMPENSA)
            with open(self.ruta_csv, "a", encoding="utf-8") as f:
                f.write(f"{self.episodio},{self.pasos_episodio},"
                        f"{self.recompensa_episodio:.3f},{victoria},{self.paso_global}\n")
            self.ultimas_victorias.append(victoria)
            self.ultimas_recompensas.append(self.recompensa_episodio)
            self.pasos_episodio = 0
            self.recompensa_episodio = 0.0

        if self.paso_global % FRECUENCIA_LOG_PASOS == 0:
            n = len(self.ultimas_recompensas)
            media = np.mean(self.ultimas_recompensas) if n else 0.0
            exito = 100 * np.mean(self.ultimas_victorias) if n else 0.0
            print(f"[paso {self.paso_global:>8}] episodios: {self.episodio:>5} | "
                  f"últimos {n}: recompensa media {media:8.2f}, metas {exito:5.1f}%")
            self.ultimas_victorias = []
            self.ultimas_recompensas = []


# ==========================================
# WRAPPERS
# ==========================================
# Acciones discretas: (aceleración, giro). 
ACCIONES = [
    (1.0,  0.0),   # 0: acelerar recto
    (1.0, -1.0),   # 1: acelerar girando a la izquierda
    (1.0,  1.0),   # 2: acelerar girando a la derecha
    (0.0, -1.0),   # 3: soltar gas y girar a la izquierda
    (0.0,  1.0),   # 4: soltar gas y girar a la derecha
    (-1.0,  0.0),  # 5: frenar / marcha atrás recto
]


class DiscreteActionWrapper(gym.ActionWrapper):
    """El agente elige un número del 0 al 5 y aquí se traduce a (aceleración, giro)."""
    def __init__(self, env):
        super().__init__(env)
        self.action_space = spaces.Discrete(len(ACCIONES))

    def action(self, action):
        # Puede llegar como int o como array de 1 elemento
        indice = int(np.asarray(action).reshape(-1)[0])
        return np.array(ACCIONES[indice], dtype=np.float32)


class NormalizarObservacionWrapper(gym.ObservationWrapper):
    """Deja los rayos entre 0 y 1 y la velocidad entre -1 y 1. No discretiza nada."""
    def __init__(self, env):
        super().__init__(env)
        self.escala = np.array([DISTANCIA_MAX_SENSOR] * NUM_RAYOS + [VELOCIDAD_MAXIMA], dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([0.0] * NUM_RAYOS + [-1.0], dtype=np.float32),
            high=np.ones(NUM_RAYOS + 1, dtype=np.float32),
            dtype=np.float32,
        )

    def observation(self, obs):
        return (obs / self.escala).astype(np.float32)


# ==========================================
# GUARDAR LA MEJOR RED (DQN)
# ==========================================
class GuardarMejorCallback(BaseCallback):
    """
    DQN sube y baja mientras aprende, y main.py guarda la red del último paso.
    Este callback evalúa el agente cada cierto tiempo en un entorno aparte y, al
    terminar, deja en el agente la mejor red encontrada (la que main.py guardará).

    Nota: 1º tiene que llegar a la meta sin azar; 2º gana la que más metas consigue con
    un 5 % de acciones al azar; 3º a igualdad de metas, la que tarda menos pasos.
    """
    def __init__(self, env_eval, cada=10_000, episodios=20, prob_azar=0.05):
        super().__init__()
        self.env_eval = env_eval
        self.cada = cada
        self.episodios = episodios
        self.prob_azar = prob_azar
        self.mejor_nota = (0.0, 0.0)
        self.mejores_pesos = None
        self.mejor_paso = None
        self.rng = np.random.default_rng(SEMILLA)

    def _episodio(self, prob_azar):
        obs, _ = self.env_eval.reset()
        pasos, fin = 0, False
        while not fin:
            if self.rng.random() < prob_azar:
                accion = int(self.rng.integers(self.env_eval.action_space.n))
            else:
                accion, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = self.env_eval.step(accion)
            pasos += 1
            fin = terminated or truncated
        return self.env_eval.unwrapped.coche.ha_ganado, pasos

    def _on_step(self):
        if self.num_timesteps % self.cada == 0 and self._episodio(0.0)[0]:
            resultados = [self._episodio(self.prob_azar) for _ in range(self.episodios)]
            exito = float(np.mean([meta for meta, _ in resultados]))
            nota = (exito, -float(np.mean([pasos for _, pasos in resultados])))
            if nota > self.mejor_nota:
                self.mejor_nota = nota
                self.mejor_paso = self.num_timesteps
                self.mejores_pesos = {k: v.clone() for k, v in self.model.policy.state_dict().items()}
        return True

    def _on_training_end(self):
        if self.mejores_pesos is None:
            print("[!] Ninguna evaluación llegó a la meta: se guarda la red del último paso.")
            return
        self.model.policy.load_state_dict(self.mejores_pesos)
        print(f"[*] Mejor red: paso {self.mejor_paso}, {100 * self.mejor_nota[0]:.0f} % de metas "
              f"y {-self.mejor_nota[1]:.0f} pasos de media (con {100 * self.prob_azar:.0f} % de azar)")


# ==========================================
# REINFORCE CON LÍNEA BASE (sobre MushroomRL)
# ==========================================
class Red(torch.nn.Module):
    """Red con las capas ocultas indicadas. Sin capas ocultas es una función lineal."""
    def __init__(self, input_shape, output_shape, ocultas=(), **kwargs):
        super().__init__()
        capas, entrada = [], input_shape[0]
        for neuronas in ocultas:
            capas += [torch.nn.Linear(entrada, neuronas), torch.nn.Tanh()]
            entrada = neuronas
        capas.append(torch.nn.Linear(entrada, output_shape[0]))
        self.red = torch.nn.Sequential(*capas)

    def forward(self, estado, **kwargs):
        return self.red(estado.float())


class ReinforceLineaBase(Agent):
    """
    El REINFORCE de MushroomRL no funciona con su política por red para acciones
    discretas, así que aquí se implementa la actualización:
        1. G = recompensa descontada desde cada paso hasta el final del episodio.
        2. ventaja = G - V(s), donde V es la línea base (otra red que predice G).
        3. Sube la probabilidad de las acciones con ventaja positiva y baja las demás.
    """
    def __init__(self, env_info, politica, linea_base, lr_politica, lr_base):
        super().__init__(env_info, politica, backend="torch")
        self.linea_base = linea_base
        self.opt_politica = torch.optim.Adam(politica.parameters(), lr=lr_politica)
        self.opt_base = torch.optim.Adam(linea_base.parameters(), lr=lr_base)
        # Para conducir basta la política: lo demás solo se usa al entrenar y no se guarda
        self._add_save_attr(linea_base="none", opt_politica="none", opt_base="none")

    def fit(self, dataset):
        lote = dataset.parse(to="torch")
        estados, acciones = lote.state.float(), lote.action
        recompensas, ultimos = lote.reward.tolist(), lote.last.tolist()

        # 1. Retornos, recorriendo los episodios de atrás hacia delante
        G = torch.zeros(len(recompensas))
        acumulado = 0.0
        for t in reversed(range(len(recompensas))):
            if ultimos[t]:
                acumulado = 0.0
            acumulado = recompensas[t] + self.env_info.gamma * acumulado
            G[t] = acumulado

        # 2. Ventaja (normalizada, para que los pasos de aprendizaje sean parecidos)
        with torch.no_grad():
            ventaja = G - self.linea_base(estados).squeeze(-1)
        ventaja = (ventaja - ventaja.mean()) / (ventaja.std() + 1e-8)

        # 3. Un paso de gradiente en la política
        perdida = -(self.policy.log_prob(estados, acciones).flatten() * ventaja).mean()
        self.opt_politica.zero_grad()
        perdida.backward()
        self.opt_politica.step()

        # 4. La línea base aprende a predecir G
        for _ in range(20):
            error = ((self.linea_base(estados).squeeze(-1) - G) ** 2).mean()
            self.opt_base.zero_grad()
            error.backward()
            self.opt_base.step()


# ==========================================
# CREACIÓN DE AGENTES (MUSHROOM RL / STABLE-BASELINES3)
# ==========================================
ALGORITMOS_SB3 = {"DQN": DQN, "PPO": PPO, "PPO (continuo)": PPO, "A2C": A2C, "SAC": SAC}
ACCIONES_CONTINUAS = ["PPO (continuo)", "SAC"]
GAMMA = 0.99


def elegir_wrappers(metodo):
    """Todos normalizan la observación. Los de acciones continuas usan las del entorno tal cual."""
    if metodo in ACCIONES_CONTINUAS:
        return [NormalizarObservacionWrapper]
    return [DiscreteActionWrapper, NormalizarObservacionWrapper]


def crear_agente(familia, metodo, modelo, construir_entorno):
    """
    Crea el agente elegido en el menú.
    Returns:
        tuple | None: (agente, wrappers, libreria, params_entrenamiento)
    """
    wrappers = elegir_wrappers(metodo)
    ocultas = ARQUITECTURAS[modelo]

    if metodo in ALGORITMOS_SB3:
        params = {"total_timesteps": NUMERO_STEPS}
        if metodo == "DQN":
            env_eval = construir_entorno(libreria="sb3", wrappers=wrappers)
            params["callback"] = GuardarMejorCallback(env_eval)
        env = construir_entorno(libreria="sb3", wrappers=wrappers)
        agente = ALGORITMOS_SB3[metodo](
            "MlpPolicy",
            env,
            gamma=GAMMA,
            policy_kwargs=dict(net_arch=ocultas),
            seed=SEMILLA,
            device="cpu",       # con redes tan pequeñas la GPU no compensa
            **HIPERPARAMETROS[metodo],
        )
        return agente, wrappers, "sb3", params

    if metodo == "REINFORCE (con línea base)":
        hp = HIPERPARAMETROS[metodo]
        env = construir_entorno(libreria="mushroom", wrappers=wrappers, gamma=GAMMA)
        torch.manual_seed(SEMILLA)
        entrada, n_acciones = env.info.observation_space.shape, (len(ACCIONES),)
        politica = BoltzmannTorchPolicy(Red, entrada, n_acciones, beta=1.0, ocultas=ocultas)
        agente = ReinforceLineaBase(
            env.info,
            politica,
            linea_base=Red(entrada, (1,), ocultas),
            lr_politica=hp["lr_politica"],
            lr_base=hp["lr_base"],
        )
        params = {"n_steps": NUMERO_STEPS, "n_episodes_per_fit": hp["episodios_por_actualizacion"]}
        return agente, wrappers, "mushroom", params

    return None
