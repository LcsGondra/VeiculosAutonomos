import argparse
import os
import time
import gymnasium as gym
import highway_env
import matplotlib
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from utils import BASE_DIR, registrar_metricas_json


# ======================================================================================
# EXERCICIO 3A: APRENDIZADO POR REFORCO (PPO vs DQN - 100.000 STEPS) NO HIGHWAY-V0
# ======================================================================================
# Configuracao exigida pelo enunciado:
#   - Ambiente: highway-v0
#   - Espaco de observacao: Kinematics dos 5 veiculos mais proximos (matriz 5x5)
#   - Espaco de acao: DiscreteMetaAction (5 acoes: LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER)
#   - Algoritmos: PPO (on-policy, 100.000 steps) e DQN (off-policy, 100.000 steps) com EvalCallback
#   - Avaliacao final: 20 episodios deterministicos por algoritmo (recompensa, velocidade, colisoes, rota)
#
# CONCLUSAO TECNICA SOBRE CONVERGENCIA (PPO vs DQN NO HIGHWAY-V0):
#   - O DQN (off-policy com Replay Buffer) tende a apresentar ganho inicial mais rapido em
#     amostras (sample efficiency) em espacos de acao discretos de baixa dimensao (5 acoes),
#     pois reutiliza transicoes passadas multiplas vezes por passo de simulacao (gradient_steps=4)
#     para refinar diretamente os valores Q(s, a).
#   - O PPO (on-policy com objetivo clipado) exige coleta de novos rollouts a cada atualizacao,
#     porem apresenta curva de aprendizado mais estavel (menor variancia entre checkpoints) e
#     permite transferencia direta de pesos de Behavioral Cloning (BC -> RL) via inicializacao
#     da rede de politica estocastica (usada no Exercicio 3B).
# ======================================================================================


def config_highway_rl():
    return {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 5,
            "features": ["presence", "x", "y", "vx", "vy"],
            "absolute": False,
            "normalize": True,
        },
        "action": {"type": "DiscreteMetaAction"},
        "lanes_count": 4,
        "vehicles_count": 15,
        "duration": 30,
        "simulation_frequency": 5,
        "policy_frequency": 1,
        "collision_reward": -1.0,
        "right_lane_reward": 0.1,
        "high_speed_reward": 0.4,
        "reward_speed_range": [20, 30],
        "normalize_reward": True,
        "offroad_terminal": True,
        "real_time_rendering": False,
    }


# Fabrica de ambiente highway-v0 compativel com SubprocVecEnv no Windows
def fabrica_env_highway(seed):
    def _init():
        try:
            gym.register_envs(highway_env)
        except Exception:
            pass
        env = gym.make("highway-v0", config=config_highway_rl())
        env = Monitor(env)
        env.reset(seed=int(seed))
        return env

    return _init


# Cria ambiente vetorizado paralelo para acelerar coleta de 100k steps em CPU
def criar_vec_env(n_envs, seed_base):
    if n_envs > 1:
        return SubprocVecEnv([fabrica_env_highway(seed_base + i) for i in range(n_envs)])
    return DummyVecEnv([fabrica_env_highway(seed_base)])


# Avalia um modelo SB3 em 20 episodios fixos coletando recompensa, velocidade, colisoes e conclusao de rota
def avaliar_modelo_sb3(modelo, n_episodios=20, seed_base=200):
    try:
        gym.register_envs(highway_env)
    except Exception:
        pass
    env = gym.make("highway-v0", config=config_highway_rl())
    recompensas = []
    velocidades = []
    colisoes = []
    conclusoes = []
    steps_eps = []
    try:
        for ep in range(int(n_episodios)):
            obs, _ = env.reset(seed=int(seed_base + ep))
            ret_ep = 0.0
            vels_ep = []
            colidiu = False
            passos = 0
            while True:
                acao, _ = modelo.predict(obs, deterministic=True)
                obs, recomp, terminated, truncated, info = env.step(int(acao))
                ret_ep += float(recomp)
                passos += 1
                vel = float(info.get("speed", getattr(env.unwrapped.vehicle, "speed", 0.0)))
                vels_ep.append(vel)
                if bool(info.get("crashed", getattr(env.unwrapped.vehicle, "crashed", False))):
                    colidiu = True
                if terminated or truncated:
                    break
            recompensas.append(ret_ep)
            velocidades.append(float(np.mean(vels_ep)) if vels_ep else 0.0)
            colisoes.append(1 if colidiu else 0)
            # Conclusao de rota: completou o horizonte da rodovia (30 s) sem colisao ou saida de pista
            conclusoes.append(1 if (not colidiu and passos >= 30) else 0)
            steps_eps.append(passos)
    finally:
        env.close()

    return {
        "recompensa_media": float(np.mean(recompensas)),
        "recompensa_std": float(np.std(recompensas)),
        "velocidade_media_mps": float(np.mean(velocidades)),
        "taxa_colisoes_pct": 100.0 * float(np.mean(colisoes)),
        "taxa_conclusao_pct": 100.0 * float(np.mean(conclusoes)),
        "steps_medio": float(np.mean(steps_eps)),
    }


# Plota curvas de recompensa media por episodio de PPO e DQN sobrepostas com faixa de desvio padrao
def plotar_curvas_ppo_dqn(arq_eval_ppo, arq_eval_dqn, caminho_saida):
    import matplotlib.pyplot as plt

    dados_ppo = np.load(arq_eval_ppo)
    dados_dqn = np.load(arq_eval_dqn)

    t_ppo = dados_ppo["timesteps"]
    m_ppo = dados_ppo["results"].mean(axis=1)
    s_ppo = dados_ppo["results"].std(axis=1)

    t_dqn = dados_dqn["timesteps"]
    m_dqn = dados_dqn["results"].mean(axis=1)
    s_dqn = dados_dqn["results"].std(axis=1)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.plot(t_ppo, m_ppo, color="#1D6FA5", linewidth=2.3, marker="o", markersize=4, label="PPO (100k steps)")
    ax.fill_between(t_ppo, m_ppo - s_ppo, m_ppo + s_ppo, color="#1D6FA5", alpha=0.16)

    ax.plot(t_dqn, m_dqn, color="#E76F51", linewidth=2.3, marker="s", markersize=4, label="DQN (100k steps)")
    ax.fill_between(t_dqn, m_dqn - s_dqn, m_dqn + s_dqn, color="#E76F51", alpha=0.16)

    ax.set_xlabel("Timesteps de Treinamento")
    ax.set_ylabel("Recompensa Media por Episodio (EvalCallback)")
    ax.set_title("Convergencia RL em highway-v0: PPO vs DQN (100.000 steps)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=170)
    plt.close(fig)


# Calcula o timestep em que a curva atingiu 90% do ganho maximo (metrica objetiva de velocidade de convergencia)
def passo_convergencia_90(arq_eval):
    dados = np.load(arq_eval)
    ts = dados["timesteps"]
    medias = dados["results"].mean(axis=1)
    limiar = float(medias[0] + 0.90 * (np.max(medias) - medias[0]))
    for t, m in zip(ts, medias):
        if m >= limiar:
            return int(t), float(np.max(medias))
    return int(ts[-1]), float(np.max(medias))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--n-envs", type=int, default=min(8, max(2, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()
    if args.auto:
        matplotlib.use("Agg")

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    n_envs = int(args.n_envs)
    total_steps = int(args.timesteps)
    eval_freq_env = max(250, 5000 // n_envs)

    print(f"=== AT - Exercicio 3A: RL PPO vs DQN em highway-v0 ({total_steps} steps, n_envs={n_envs}) ===")

    # 1) Treinamento PPO (100.000 steps) com EvalCallback
    dir_ppo = BASE_DIR / "logs_ex3a_ppo"
    dir_ppo.mkdir(parents=True, exist_ok=True)
    vec_ppo = criar_vec_env(n_envs, seed_base=10)
    eval_env_ppo = DummyVecEnv([fabrica_env_highway(900)])
    cb_ppo = EvalCallback(
        eval_env_ppo,
        best_model_save_path=str(dir_ppo),
        log_path=str(dir_ppo),
        eval_freq=eval_freq_env,
        n_eval_episodes=8,
        deterministic=True,
        verbose=0,
    )
    t0 = time.perf_counter()
    modelo_ppo = PPO(
        "MlpPolicy",
        vec_ppo,
        policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "activation_fn": torch.nn.Tanh},
        learning_rate=5e-4,
        n_steps=256,
        batch_size=64,
        n_epochs=10,
        gamma=0.85,
        gae_lambda=0.95,
        clip_range=0.2,
        seed=42,
        device="cpu",
        verbose=0,
    )
    modelo_ppo.learn(total_timesteps=total_steps, callback=cb_ppo)
    tempo_ppo = time.perf_counter() - t0
    vec_ppo.close()
    eval_env_ppo.close()

    arq_best_ppo = dir_ppo / "best_model.zip"
    modelo_ppo_best = PPO.load(str(arq_best_ppo if arq_best_ppo.exists() else modelo_ppo))
    caminho_ppo_final = BASE_DIR / "at-3a_ppo_best.zip"
    modelo_ppo_best.save(str(caminho_ppo_final))

    # 2) Treinamento DQN (100.000 steps) com EvalCallback
    dir_dqn = BASE_DIR / "logs_ex3a_dqn"
    dir_dqn.mkdir(parents=True, exist_ok=True)
    vec_dqn = criar_vec_env(n_envs, seed_base=50)
    eval_env_dqn = DummyVecEnv([fabrica_env_highway(901)])
    cb_dqn = EvalCallback(
        eval_env_dqn,
        best_model_save_path=str(dir_dqn),
        log_path=str(dir_dqn),
        eval_freq=eval_freq_env,
        n_eval_episodes=8,
        deterministic=True,
        verbose=0,
    )
    t0 = time.perf_counter()
    modelo_dqn = DQN(
        "MlpPolicy",
        vec_dqn,
        policy_kwargs={"net_arch": [128, 128]},
        learning_rate=5e-4,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=64,
        gamma=0.85,
        train_freq=4,
        gradient_steps=4,
        target_update_interval=400,
        exploration_fraction=0.35,
        exploration_final_eps=0.05,
        seed=42,
        device="cpu",
        verbose=0,
    )
    modelo_dqn.learn(total_timesteps=total_steps, callback=cb_dqn)
    tempo_dqn = time.perf_counter() - t0
    vec_dqn.close()
    eval_env_dqn.close()

    arq_best_dqn = dir_dqn / "best_model.zip"
    modelo_dqn_best = DQN.load(str(arq_best_dqn if arq_best_dqn.exists() else modelo_dqn))
    caminho_dqn_final = BASE_DIR / "at-3a_dqn_best.zip"
    modelo_dqn_best.save(str(caminho_dqn_final))

    # Copia historicos de avaliacao para arquivos estaveis na raiz do at/
    arq_eval_ppo = BASE_DIR / "at-3a_eval_ppo.npz"
    arq_eval_dqn = BASE_DIR / "at-3a_eval_dqn.npz"
    np.savez(arq_eval_ppo, **dict(np.load(dir_ppo / "evaluations.npz")))
    np.savez(arq_eval_dqn, **dict(np.load(dir_dqn / "evaluations.npz")))

    # 3) Avaliacao padronizada em 20 episodios deterministicos
    met_ppo = avaliar_modelo_sb3(modelo_ppo_best, n_episodios=args.eval_episodes, seed_base=200)
    met_dqn = avaliar_modelo_sb3(modelo_dqn_best, n_episodios=args.eval_episodes, seed_base=200)
    conv_ppo_step, pico_ppo = passo_convergencia_90(arq_eval_ppo)
    conv_dqn_step, pico_dqn = passo_convergencia_90(arq_eval_dqn)

    linhas = [
        {
            "algoritmo": "PPO",
            "timesteps": total_steps,
            "tempo_treino_s": round(tempo_ppo, 2),
            "step_conv_90pct": conv_ppo_step,
            "pico_eval_recompensa": round(pico_ppo, 3),
            "recompensa_media": round(met_ppo["recompensa_media"], 3),
            "recompensa_std": round(met_ppo["recompensa_std"], 3),
            "velocidade_media_mps": round(met_ppo["velocidade_media_mps"], 2),
            "taxa_colisoes_pct": round(met_ppo["taxa_colisoes_pct"], 2),
            "taxa_conclusao_pct": round(met_ppo["taxa_conclusao_pct"], 2),
            "steps_medio": round(met_ppo["steps_medio"], 2),
        },
        {
            "algoritmo": "DQN",
            "timesteps": total_steps,
            "tempo_treino_s": round(tempo_dqn, 2),
            "step_conv_90pct": conv_dqn_step,
            "pico_eval_recompensa": round(pico_dqn, 3),
            "recompensa_media": round(met_dqn["recompensa_media"], 3),
            "recompensa_std": round(met_dqn["recompensa_std"], 3),
            "velocidade_media_mps": round(met_dqn["velocidade_media_mps"], 2),
            "taxa_colisoes_pct": round(met_dqn["taxa_colisoes_pct"], 2),
            "taxa_conclusao_pct": round(met_dqn["taxa_conclusao_pct"], 2),
            "steps_medio": round(met_dqn["steps_medio"], 2),
        },
    ]
    df_eval = pd.DataFrame(linhas)
    caminho_csv = BASE_DIR / "at-3a_avaliacao_20eps.csv"
    caminho_fig = BASE_DIR / "at-3a_curvas_ppo_dqn.png"
    df_eval.to_csv(caminho_csv, index=False)
    plotar_curvas_ppo_dqn(arq_eval_ppo, arq_eval_dqn, caminho_fig)

    melhor_alg = "PPO" if met_ppo["recompensa_media"] >= met_dqn["recompensa_media"] else "DQN"
    mais_rapido = "PPO" if conv_ppo_step <= conv_dqn_step else "DQN"

    print("\nAlgoritmo | Recompensa Media (20 eps) | Vel. Media (m/s) | Colisoes (%) | Conclusao (%) | Tempo (s) | Conv. 90% (steps)")
    print("--------------------------------------------------------------------------------------------------------------------------")
    for r in linhas:
        print(
            f"{r['algoritmo']:<9} | {r['recompensa_media']:>10.3f} +- {r['recompensa_std']:<11.3f} | "
            f"{r['velocidade_media_mps']:>16.2f} | {r['taxa_colisoes_pct']:>12.1f} | "
            f"{r['taxa_conclusao_pct']:>13.1f} | {r['tempo_treino_s']:>9.2f} | {r['step_conv_90pct']:>17d}"
        )
    print(f"\nMelhor desempenho final : {melhor_alg} | Convergencia mais rapida (90% ganho): {mais_rapido}")

    registrar_metricas_json(
        "ex3a",
        {
            "timesteps": total_steps,
            "n_episodios_eval": int(args.eval_episodes),
            "melhor_algoritmo": melhor_alg,
            "convergencia_mais_rapida": mais_rapido,
            "PPO": linhas[0],
            "DQN": linhas[1],
        },
    )
    print(f"Arquivos salvos: {caminho_fig.name}, {caminho_csv.name}, {caminho_ppo_final.name}, {caminho_dqn_final.name}")


if __name__ == "__main__":
    main()
