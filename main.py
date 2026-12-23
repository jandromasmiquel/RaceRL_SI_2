import pygame
import sys
import os
import torch
import numpy as np
import gymnasium as gym
from gymnasium.envs.registration import register
import traceback

from config import *
from environment import EntornoCarrerasRL
from utils import (
    cargar_todas_las_pistas,
    obtener_nombre_mapa,
    sanitizar_nombre,
    obtener_nombre_log,
    registrar_log,
)
from ui import mostrar_menu, seleccionar_mapa, pedir_entrada_numero

from mushroom_rl.rl_utils.parameters import Parameter
from mushroom_rl.environments.gymnasium_env import Gymnasium
from mushroom_rl.core import Core, MushroomObject

from alumno import *

os.environ['SDL_VIDEO_WINDOW_POS'] = "0,30"
torch.set_num_threads(1)

register(
    id='EntornoCarreras-v0',
    entry_point='environment:EntornoCarrerasRL',
)


# ==========================================
# UTILIDADES DE WRAPPERS Y MODELOS
# ==========================================
def normalizar_wrappers(wrappers):
    """Convierte una lista de clases o tuplas (clase, kwargs) a formato [(clase, kwargs), ...]."""
    if not wrappers:
        return []
    resultado = []
    for w in wrappers:
        if isinstance(w, tuple):
            resultado.append(w)
        else:
            resultado.append((w, {}))
    return resultado


def aplicar_wrappers(env, wrappers):
    """Aplica secuencialmente los wrappers de Gymnasium al entorno."""
    for wrapper_cls, wrapper_kwargs in normalizar_wrappers(wrappers):
        env = wrapper_cls(env, **wrapper_kwargs)
    return env


def construir_info_modelo(libreria, familia, metodo, modelo, modo_reinicio):
    """Construye el nombre legible del agente y la ruta del archivo de pesos (independiente del mapa)."""
    modo_str = "Reinicio" if modo_reinicio else "Goma"
    detalle_modelo = f", {modelo}" if modelo else ""
    nombre_agente = f"{metodo} ({familia}, {libreria.upper()}, {modo_str}{detalle_modelo})"

    prefijo = "msh" if libreria == "mushroom" else "sb3"
    extension = ".msh" if libreria == "mushroom" else ".zip"
    metodo_limpio = sanitizar_nombre(metodo)
    familia_limpia = sanitizar_nombre(familia)[:3]
    modo_limpio = "reinicio" if modo_reinicio else "goma"

    archivo_modelo = f"{prefijo}_{metodo_limpio}_{familia_limpia}_{modo_limpio}"
    if modelo:
        archivo_modelo += f"_{sanitizar_nombre(modelo)}"
    archivo_modelo += extension

    ruta_completa = os.path.join(MODELS_DIR, archivo_modelo)
    return nombre_agente, ruta_completa


def gestion_eventos(env, salir, estado, recompensa_total, vista_ia, mostrar_sensores):
    for evento in pygame.event.get():
        if evento.type == pygame.QUIT:
            env.close()
            sys.exit()
        if evento.type == pygame.KEYDOWN:
            if evento.key == pygame.K_ESCAPE:
                salir = True
            if evento.key == pygame.K_RETURN:
                env.unwrapped.siguiente_pista()
                estado, _ = env.reset()
                recompensa_total = 0.0
            if evento.key == pygame.K_m:
                vista_ia = not vista_ia
            if evento.key == pygame.K_n:
                mostrar_sensores = not mostrar_sensores
    return salir, estado, recompensa_total, vista_ia, mostrar_sensores


# ==========================================
# SUBPROGRAMAS DE LOS MODOS DE JUEGO
# ==========================================
def modo_jugar_solo(pistas_cargadas, mapa_idx, modo_reinicio):
    gym_env = EntornoCarrerasRL(
        pistas_globales=pistas_cargadas,
        indice_pista_inicial=mapa_idx,
        modo_reinicio=modo_reinicio,
        renderizar=True,
    )
    estado, _ = gym_env.reset()

    salir = False
    vista_ia = False
    mostrar_sensores = True
    recompensa_total = 0.0

    while True:
        teclas = pygame.key.get_pressed()
        accel = 1.0 if (teclas[pygame.K_UP] or teclas[pygame.K_w]) else -1.0 if (teclas[pygame.K_DOWN] or teclas[pygame.K_s]) else 0.0
        steer = -1.0 if (teclas[pygame.K_LEFT] or teclas[pygame.K_a]) else 1.0 if (teclas[pygame.K_RIGHT] or teclas[pygame.K_d]) else 0.0
        accion_continua = np.array([accel, steer], dtype=np.float32)

        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                gym_env.close()
                sys.exit()
            if evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_ESCAPE:
                    salir = True
                if evento.key == pygame.K_RETURN:
                    gym_env.siguiente_pista()
                    estado, _ = gym_env.reset()
                    recompensa_total = 0.0
                if evento.key == pygame.K_m:
                    vista_ia = not vista_ia
                if evento.key == pygame.K_n:
                    mostrar_sensores = not mostrar_sensores

        if salir:
            break

        siguiente_estado, recompensa, terminated, truncated, _ = gym_env.step(accion_continua)
        recompensa_total += recompensa

        if terminated or truncated:
            estado, _ = gym_env.reset()
            recompensa_total = 0.0
        else:
            estado = siguiente_estado

        texto_marcador = f"SCORE: {recompensa_total:7.1f}"
        gym_env.render(
            textos_info=[
                "MODO ARCADE",
                "Flechas: Conducir",
                "[N]: Láseres",
                "[ENTER]: Cambiar Pista",
                "[ESC]: Salir",
            ],
            mostrar_sensores=mostrar_sensores,
            marcador=texto_marcador,
        )

    gym_env.close()


def modo_evaluar_agente(
    agente,
    nombre_agente,
    pistas_cargadas,
    mapa_idx,
    modo_reinicio,
    wrappers=None,
    libreria="mushroom",
):
    gym_env = EntornoCarrerasRL(
        pistas_globales=pistas_cargadas,
        indice_pista_inicial=mapa_idx,
        modo_reinicio=modo_reinicio,
        renderizar=True,
    )
    env = aplicar_wrappers(gym_env, wrappers)

    estado, info = env.reset()
    salir = False
    vista_ia = False
    mostrar_sensores = True
    recompensa_total = 0.0

    es_obs_discreta = isinstance(env.observation_space, gym.spaces.Discrete)
    es_acc_discreta = isinstance(env.action_space, gym.spaces.Discrete)
    es_backend_torch = (libreria == "mushroom" and getattr(agente, "_agent_backend", "numpy") == "torch")

    def preparar_obs_mushroom(obs):
        arr = np.array([obs]) if es_obs_discreta else np.asarray(obs, dtype=np.float32)
        if es_backend_torch:
            dtype = torch.long if es_obs_discreta else torch.float32
            return torch.as_tensor(arr, dtype=dtype)
        return arr

    if libreria == "mushroom":
        if Parameter is not None and hasattr(agente, 'policy') and hasattr(agente.policy, 'set_epsilon'):
            agente.policy.set_epsilon(Parameter(0.05))
        if hasattr(agente, 'episode_start'):
            obs_inicial = preparar_obs_mushroom(estado)
            try:
                agente.episode_start(obs_inicial, info)
            except TypeError:
                agente.episode_start()

    while True:
        salir, estado, recompensa_total, vista_ia, mostrar_sensores = gestion_eventos(
            env, salir, estado, recompensa_total, vista_ia, mostrar_sensores
        )

        if salir:
            break

        # 1. El agente decide una acción según su librería y tipo de espacios
        if libreria == "mushroom":
            obs_msh = preparar_obs_mushroom(estado)
            accion_raw = agente.draw_action(obs_msh)
            if isinstance(accion_raw, torch.Tensor):
                accion_raw = accion_raw.detach().cpu().numpy()
        elif libreria == "sb3":
            accion_raw, _ = agente.predict(estado, deterministic=True)
        else:
            raise ValueError(f"Librería no soportada: '{libreria}'")

        if es_acc_discreta:
            accion = int(np.asarray(accion_raw).item())
        else:
            accion = np.asarray(accion_raw, dtype=np.float32).reshape(env.action_space.shape)

        # 2. El entorno ejecuta la física
        siguiente_estado, r, terminated, truncated, _ = env.step(accion)
        recompensa_total += r

        texto_marcador = f"SCORE: {recompensa_total:7.1f}"
        env.unwrapped.render(
            textos_info=[
                f"EVALUANDO: {nombre_agente}",
                "IA al mando",
                "[N]: Láseres",
                "[ENTER]: Cambiar Pista",
                "[ESC]: Salir",
            ],
            mostrar_sensores=mostrar_sensores,
            marcador=texto_marcador,
        )

        if terminated or truncated:
            break

        estado = siguiente_estado

    env.close()


def modo_entrenar_agente(
    agente,
    env,
    ruta_modelo,
    nombre_agente,
    ruta_log,
    libreria="mushroom",
    params_entrenamiento=None,
):
    params = dict(params_entrenamiento) if params_entrenamiento else {}

    registrar_log(ruta_log, f"\n{'='*60}")
    registrar_log(ruta_log, f"[*] INICIANDO ENTRENAMIENTO ({libreria.upper()}): {nombre_agente}")
    registrar_log(ruta_log, f"[*] Parámetros de entrenamiento: {params}")

    logger = LoggerEntrenamiento(agente, ruta_log)

    if libreria == "mushroom":
        if Core is None:
            raise ImportError("MushroomRL no está instalado en este entorno de Python.")
        core = Core(agente, env, callback_step=logger)
        if not params:
            params = {"n_steps": NUMERO_STEPS, "n_steps_per_fit": 1}
        params.setdefault("render", False)
        core.learn(**params)
        agente.save(ruta_modelo)

    elif libreria == "sb3":
        try:
            from stable_baselines3.common.callbacks import BaseCallback, CallbackList
        except ImportError as exc:
            raise ImportError(
                "Stable-Baselines3 no está instalado. Instálalo con: pip install stable-baselines3"
            ) from exc

        class SB3LoggerAdapter(BaseCallback):
            """Adapta los pasos de Stable-Baselines3 al formato de sample de LoggerEntrenamiento."""
            def __init__(self, logger_alumno, verbose=0):
                super().__init__(verbose)
                self.logger_alumno = logger_alumno

            def _on_step(self) -> bool:
                recompensa = float(self.locals["rewards"][0])
                done = bool(self.locals["dones"][0])
                info = self.locals.get("infos", [{}])[0]
                truncated = bool(info.get("TimeLimit.truncated", False))
                absorbing = done and not truncated
                obs = getattr(self.model, "_last_obs", [None])[0]
                if done and "terminal_observation" in info:
                    new_obs = info["terminal_observation"]
                else:
                    new_obs = self.locals.get("new_obs", [None])[0]
                action = self.locals.get("actions", [None])[0]
                self.logger_alumno((obs, action, recompensa, new_obs, absorbing, done))
                return True

        if not params:
            params = {"total_timesteps": NUMERO_STEPS}

        adapter = SB3LoggerAdapter(logger)
        if "callback" in params and params["callback"] is not None:
            cb_usuario = params["callback"]
            if isinstance(cb_usuario, list):
                params["callback"] = CallbackList([adapter] + cb_usuario)
            else:
                params["callback"] = CallbackList([adapter, cb_usuario])
        else:
            params["callback"] = adapter

        agente.learn(**params)
        agente.save(ruta_modelo)

    else:
        raise ValueError(f"Librería no reconocida: '{libreria}'. Debe ser 'mushroom' o 'sb3'.")

    registrar_log(ruta_log, f"[*] Entrenamiento finalizado y modelo guardado en {ruta_modelo}")


# ==========================================
# PUNTO DE ENTRADA PRINCIPAL
# ==========================================
if __name__ == "__main__":
    pygame.init()
    pygame.font.init()

    pantalla_menu = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("MyRace RL (MushroomRL & Stable-Baselines3)")

    fuente_titulo = pygame.font.SysFont("Consolas", 40, bold=True)
    fuente_opc = pygame.font.SysFont("Consolas", 24)

    programIcon = pygame.image.load(os.path.join(IMAGES_DIR, "car_1.png"))
    pygame.display.set_icon(programIcon)

    pistas_cargadas = cargar_todas_las_pistas()
    opc_princ = ["Jugar solo (Humano)", "Evaluar un agente", "Entrenar nuevo agente", "Salir"]

    while True:
        pantalla_menu = pygame.display.set_mode((800, 600))
        modo = mostrar_menu(pantalla_menu, fuente_titulo, fuente_opc, "MENÚ PRINCIPAL", opc_princ)

        if modo == len(opc_princ) or modo is None:
            break

        if modo == 1:
            mapa_idx, modo_reinicio = seleccionar_mapa(pantalla_menu, fuente_titulo, fuente_opc, pistas_cargadas)
            if mapa_idx is not None:
                modo_jugar_solo(pistas_cargadas, mapa_idx, modo_reinicio)
            continue

        lista_familias = list(MENU_AGENTES.keys())
        opc_familias = lista_familias + ["Volver"]

        elec_fam = mostrar_menu(pantalla_menu, fuente_titulo, fuente_opc, "FAMILIA DE ALGORITMOS", opc_familias)
        if elec_fam is None or elec_fam == len(opc_familias):
            continue

        familia_elegida = lista_familias[elec_fam - 1]
        info_familia = MENU_AGENTES[familia_elegida]

        lista_metodos = info_familia.get("métodos", info_familia.get("metodos", []))
        opc_metodos = lista_metodos + ["Volver"]
        elec_met = mostrar_menu(pantalla_menu, fuente_titulo, fuente_opc, f"MÉTODOS: {familia_elegida.upper()}", opc_metodos)
        if elec_met is None or elec_met == len(opc_metodos):
            continue
        metodo_elegido = lista_metodos[elec_met - 1]

        modelo_elegido = None
        lista_modelos = info_familia.get("modelos", [])
        if lista_modelos:
            opc_modelos = lista_modelos + ["Volver"]
            elec_mod = mostrar_menu(pantalla_menu, fuente_titulo, fuente_opc, f"MODELO PARA {metodo_elegido}", opc_modelos)
            if elec_mod is None or elec_mod == len(opc_modelos):
                continue
            modelo_elegido = lista_modelos[elec_mod - 1]

        mapa_idx, modo_reinicio = seleccionar_mapa(pantalla_menu, fuente_titulo, fuente_opc, pistas_cargadas)
        if mapa_idx is None:
            continue

        # --- FÁBRICA DE ENTORNO PARA EL ALUMNO (MUSHROOM RL / SB3) ---
        env_args_entrenamiento = dict(
            pistas_globales=pistas_cargadas,
            indice_pista_inicial=mapa_idx,
            modo_reinicio=modo_reinicio,
            renderizar=False,
        )

        estado_entorno = {"env": None}

        def construir_entorno(libreria="mushroom", wrappers=None, gamma=0.99, horizon=MAX_PASOS_POR_EPISODIO):
            lib = libreria.lower().strip()
            wrappers_norm = normalizar_wrappers(wrappers)
            if lib == "mushroom":
                if Gymnasium is None:
                    raise ImportError("MushroomRL no está instalado en este entorno de Python.")
                env = Gymnasium(
                    'EntornoCarreras-v0',
                    horizon=horizon,
                    gamma=gamma,
                    wrappers=wrappers_norm,
                    **env_args_entrenamiento,
                )
            elif lib == "sb3":
                env_base = EntornoCarrerasRL(**env_args_entrenamiento)
                env = aplicar_wrappers(env_base, wrappers_norm)
            else:
                raise ValueError(f"Librería no soportada: '{libreria}'. Usa 'mushroom' o 'sb3'.")
            estado_entorno["env"] = env
            return env

        # --- INSTANCIACIÓN DEL AGENTE (ALUMNO) ---
        try:
            resultado = crear_agente(familia_elegida, metodo_elegido, modelo_elegido, construir_entorno)
        except Exception as e:
            print(f"[!] Error al crear el agente '{metodo_elegido}': {e}")
            traceback.print_exc()
            continue

        if resultado is None:
            print(f"[!] El método '{metodo_elegido}' ({familia_elegida}) no está implementado en alumno.py.")
            continue

        try:
            agente, wrappers_agente, libreria, params_entrenamiento = resultado
        except (TypeError, ValueError):
            print("[!] crear_agente debe devolver una tupla: (agente, wrappers, libreria, params_entrenamiento).")
            continue

        if agente is None:
            print(f"[!] Error instanciando el agente '{metodo_elegido}' ({familia_elegida}).")
            continue

        libreria = libreria.lower().strip()
        wrappers_agente = normalizar_wrappers(wrappers_agente)

        nombre_agente, ruta_completa = construir_info_modelo(
            libreria, familia_elegida, metodo_elegido, modelo_elegido, modo_reinicio
        )

        if modo == 2:
            # En evaluación cerramos el entorno auxiliar de entrenamiento y cargamos los pesos guardados
            if estado_entorno["env"] is not None:
                try:
                    estado_entorno["env"].close()
                except Exception:
                    pass

            if not os.path.exists(ruta_completa):
                print(f"[!] No se encontró el modelo entrenado en: {ruta_completa}")
                print("[!] Entrena primero este agente en el modo seleccionado.")
                continue

            try:
                if libreria == "mushroom":
                    if MushroomObject is None:
                        raise ImportError("MushroomRL no está instalado en este entorno de Python.")
                    agente_cargado = MushroomObject.load(ruta_completa)
                elif libreria == "sb3":
                    agente_cargado = type(agente).load(ruta_completa)
                else:
                    raise ValueError(f"Librería no soportada: '{libreria}'.")

                modo_evaluar_agente(
                    agente_cargado,
                    nombre_agente,
                    pistas_cargadas,
                    mapa_idx,
                    modo_reinicio,
                    wrappers=wrappers_agente,
                    libreria=libreria,
                )
            except Exception as e:
                print(f"[!] Error al cargar o evaluar el agente ({libreria}): {e}")
                traceback.print_exc()

        elif modo == 3:
            env_entrenamiento = estado_entorno["env"]
            if env_entrenamiento is None:
                env_entrenamiento = construir_entorno(libreria=libreria, wrappers=wrappers_agente)

            # Aviso visual en la ventana mientras el entrenamiento se ejecuta en consola
            pantalla_menu.fill((30, 30, 35))
            txt_ent = fuente_titulo.render("ENTRENANDO AGENTE...", True, (255, 200, 0))
            txt_sub = fuente_opc.render(
                f"{metodo_elegido} ({libreria.upper()}) - {obtener_nombre_mapa(mapa_idx)}",
                True,
                (200, 200, 200),
            )
            txt_info = fuente_opc.render("Consulta la consola para ver el progreso", True, (150, 150, 150))
            pantalla_menu.blit(txt_ent, txt_ent.get_rect(center=(400, 240)))
            pantalla_menu.blit(txt_sub, txt_sub.get_rect(center=(400, 310)))
            pantalla_menu.blit(txt_info, txt_info.get_rect(center=(400, 370)))
            pygame.display.flip()

            ruta_log = obtener_nombre_log()
            try:
                modo_entrenar_agente(
                    agente,
                    env_entrenamiento,
                    ruta_completa,
                    nombre_agente,
                    ruta_log,
                    libreria=libreria,
                    params_entrenamiento=params_entrenamiento,
                )
            except Exception as e:
                print(f"[!] Error durante el entrenamiento ({libreria}): {e}")
                traceback.print_exc()
            finally:
                try:
                    env_entrenamiento.close()
                except Exception:
                    pass

    pygame.quit()
