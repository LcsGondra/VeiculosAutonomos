import argparse
import os
import subprocess
import sys
import time
import gymnasium as gym
import highway_env
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from simple_pid import PID
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from ex3a import avaliar_modelo_sb3, config_highway_rl, criar_vec_env, fabrica_env_highway
from utils import BASE_DIR, registrar_metricas_json


# ======================================================================================
# EXERCICIO 3B: COMPARACAO BC vs PID vs RL E FINE-TUNING BC -> RL (+50.000 STEPS PPO)
# ======================================================================================
# Comparacao controlada no mesmo ambiente highway-v0 (obs cinematica 5 veiculos, 5 acoes
# discretas, mesmos 20 episodios de teste seeds 200..219) reunindo todos os paradigmas:
#   1. PID + Regras (controle classico analitico via simple-pid)
#   2. Behavioral Cloning (BC - rede MLP PyTorch treinada por imitacao supervisionada)
#   3. Melhor agente RL treinado do zero (Exercicio 3A - 100.000 steps)
#   4. Fine-tuning BC -> RL (PPO inicializado com os pesos exatos da rede BC + 50.000 steps)
#
# CENARIOS DE APLICACAO EM SISTEMAS AUTONOMOS REAIS:
#   - PID / Controle Classico: preferivel na camada de atuacao de baixo nivel (100-500 Hz)
#     onde garantias matematicas de estabilidade, determinismo, certificacao ISO 26262 e
#     latencia sub-milissegundo sao obrigatorias (como validado no TP3 Ex 4A/4B).
#   - Behavioral Cloning (BC): ideal quando ha grandes frotas gravando motoristas humanos
#     peritos e deseja-se bootstrap rapido de comportamento naturalista; porem sofre
#     distribution shift O(T^2) fora da distribuicao de treino (como medido no TP3 Ex 3B:
#     queda de 100.08 m para 57.11 m em curvas, mitigada em +20.9% pelo DAgger).
#   - Aprendizado por Reforco (RL): preferivel em tomada de decisao tatica interativa sob
#     trafego denso/estocastico (ultrapassagens, mesclagens, negociacao de gap), onde
#     otimizar recompensas de longo prazo em simulacao supera regras rigidas.
#   - Fine-tuning BC -> RL: estado da arte industrial para inicializar politicas neurais
#     em regiao segura (evitando exploracao aleatoria perigosa) e depois otimizar em malha
#     fechada contra distribution shift com menos interacoes do que RL puro.
# ======================================================================================


# Controlador classico PID longitudinal + regras de faixa mapeado nas 5 acoes discretas do highway-v0
class AgentePIDHighway:
    def __init__(self, vel_alvo_mps=25.0):
        self.vel_alvo = float(vel_alvo_mps)
        self.pid_vel = PID(0.35, 0.02, 0.05, setpoint=self.vel_alvo, sample_time=None, output_limits=(-1.0, 1.0))

    def reset(self):
        self.pid_vel.reset()

    # Decide entre [0: LANE_LEFT, 1: IDLE, 2: LANE_RIGHT, 3: FASTER, 4: SLOWER]
    def prever(self, env):
        base = env.unwrapped
        ego = base.vehicle
        vel = float(ego.speed)
        faixa_ego = int(ego.lane_index[2])
        n_faixas = int(base.config.get("lanes_count", 4))
        s_ego = float(ego.position[0])

        gap_frente = {f: float("inf") for f in range(n_faixas)}
        gap_tras = {f: float("inf") for f in range(n_faixas)}
        vel_frente = {f: 30.0 for f in range(n_faixas)}
        for v in base.road.vehicles:
            if v is ego:
                continue
            f = int(v.lane_index[2])
            if not (0 <= f < n_faixas):
                continue
            dx = float(v.position[0] - s_ego)
            if dx > 0.0 and dx < gap_frente[f]:
                gap_frente[f] = dx
                vel_frente[f] = float(v.speed)
            elif dx <= 0.0 and abs(dx) < gap_tras[f]:
                gap_tras[f] = abs(dx)

        dist_f = gap_frente[faixa_ego]
        vel_f = vel_frente[faixa_ego]
        dist_seg = 12.0 + 1.15 * vel

        # 1) Se ha veiculo lento ou proximo na faixa atual, tenta mudar para faixa segura com maior folga
        if dist_f < max(28.0, dist_seg):
            melhor_acao = None
            melhor_gap = dist_f + 6.0
            if faixa_ego > 0 and gap_frente[faixa_ego - 1] > melhor_gap and gap_tras[faixa_ego - 1] > 14.0:
                melhor_acao = 0
                melhor_gap = gap_frente[faixa_ego - 1]
            if faixa_ego + 1 < n_faixas and gap_frente[faixa_ego + 1] > melhor_gap and gap_tras[faixa_ego + 1] > 14.0:
                melhor_acao = 2
            if melhor_acao is not None:
                return melhor_acao
            if dist_f < dist_seg:
                return 4

        # 2) Controle PID longitudinal (FASTER / SLOWER / IDLE)
        alvo = self.vel_alvo if dist_f > 42.0 else min(self.vel_alvo, vel_f)
        self.pid_vel.setpoint = alvo
        cmd = float(self.pid_vel(vel, dt=1.0))
        if cmd > 0.30:
            return 3
        if cmd < -0.30:
            return 4
        return 1


# Rede MLP de Behavioral Cloning com topologia identica ao ator MlpPolicy do PPO (64 -> 64 -> 5, Tanh)
class PoliticaBCMLP(nn.Module):
    def __init__(self, obs_dim=25, n_acoes=5):
        super().__init__()
        self.policy_net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.action_net = nn.Linear(64, n_acoes)

    def forward(self, x):
        return self.action_net(self.policy_net(x))

    def prever_acao(self, obs):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32).reshape(1, -1))
        with torch.no_grad():
            logits = self.forward(x)
        return int(torch.argmax(logits, dim=1).item())


# Avalia agente generico (PID ou BC) nos mesmos 20 episodios deterministicos do Ex 3A
def avaliar_agente_custom(funcao_acao, reset_fn=None, n_episodios=20, seed_base=200):
    try:
        gym.register_envs(highway_env)
    except Exception:
        pass
    env = gym.make("highway-v0", config=config_highway_rl())
    recompensas, velocidades, colisoes, conclusoes, steps_eps = [], [], [], [], []
    try:
        for ep in range(int(n_episodios)):
            obs, _ = env.reset(seed=int(seed_base + ep))
            if reset_fn is not None:
                reset_fn()
            ret_ep = 0.0
            vels_ep = []
            colidiu = False
            passos = 0
            while True:
                acao = int(funcao_acao(env, obs))
                obs, recomp, terminated, truncated, info = env.step(acao)
                ret_ep += float(recomp)
                passos += 1
                vels_ep.append(float(info.get("speed", getattr(env.unwrapped.vehicle, "speed", 0.0))))
                if bool(info.get("crashed", getattr(env.unwrapped.vehicle, "crashed", False))):
                    colidiu = True
                if terminated or truncated:
                    break
            recompensas.append(ret_ep)
            velocidades.append(float(np.mean(vels_ep)) if vels_ep else 0.0)
            colisoes.append(1 if colidiu else 0)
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


# Coleta demonstracoes do perito (combinando politicas peritas em seeds de treino) para treinar BC
def coletar_dataset_bc(modelo_perito, n_episodios=110, seed_base=500):
    try:
        gym.register_envs(highway_env)
    except Exception:
        pass
    env = gym.make("highway-v0", config=config_highway_rl())
    xs, ys = [], []
    try:
        for ep in range(int(n_episodios)):
            obs, _ = env.reset(seed=int(seed_base + ep))
            while True:
                acao, _ = modelo_perito.predict(obs, deterministic=True)
                xs.append(np.asarray(obs, dtype=np.float32).reshape(-1))
                ys.append(int(acao))
                obs, _, terminated, truncated, _ = env.step(int(acao))
                if terminated or truncated:
                    break
    finally:
        env.close()
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


# Treina politica BC MLP por Cross-Entropy Loss com split 85/15 treino/validacao
def treinar_bc(xs, ys, epocas=45, batch_size=128, lr=2e-3, seed=42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(xs))
    corte = int(0.85 * len(xs))
    x_tr, y_tr = xs[perm[:corte]], ys[perm[:corte]]
    x_va, y_va = xs[perm[corte:]], ys[perm[corte:]]

    modelo = PoliticaBCMLP(obs_dim=xs.shape[1], n_acoes=5)
    otim = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=1e-4)
    criterio = nn.CrossEntropyLoss()

    melhor_acc = -1.0
    melhor_estado = None
    t0 = time.perf_counter()
    for _ in range(int(epocas)):
        modelo.train()
        ordem = rng.permutation(len(x_tr))
        for ini in range(0, len(x_tr), batch_size):
            idx = ordem[ini : ini + batch_size]
            bx = torch.from_numpy(x_tr[idx])
            by = torch.from_numpy(y_tr[idx])
            otim.zero_grad()
            loss = criterio(modelo(bx), by)
            loss.backward()
            otim.step()

        modelo.eval()
        with torch.no_grad():
            pred_va = torch.argmax(modelo(torch.from_numpy(x_va)), dim=1).numpy()
            acc_va = float(np.mean(pred_va == y_va))
            if acc_va > melhor_acc:
                melhor_acc = acc_va
                melhor_estado = {k: v.clone() for k, v in modelo.state_dict().items()}

    tempo_s = time.perf_counter() - t0
    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    modelo.eval()
    return modelo, melhor_acc * 100.0, tempo_s


# Transfere exatamente os pesos treinados do BC para o ator da politica PPO do Stable Baselines3
def transferir_pesos_bc_para_ppo(modelo_bc, modelo_ppo):
    with torch.no_grad():
        modelo_ppo.policy.mlp_extractor.policy_net.load_state_dict(modelo_bc.policy_net.state_dict())
        modelo_ppo.policy.action_net.load_state_dict(modelo_bc.action_net.state_dict())


# Plota curva do fine-tuning BC -> RL (50k steps) e comparacao multi-metrica BC vs PID vs RL vs BC->RL
def plotar_comparacao_e_finetuning(arq_eval_ft, met_bc, tabela_df, caminho_saida):
    import matplotlib.pyplot as plt

    dados_ft = np.load(arq_eval_ft)
    ts_ft = np.r_[0, dados_ft["timesteps"]]
    med_ft = np.r_[met_bc["recompensa_media"], dados_ft["results"].mean(axis=1)]
    std_ft = np.r_[met_bc["recompensa_std"], dados_ft["results"].std(axis=1)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))

    # Painel 1: Evolucao do fine-tuning BC -> RL (+50.000 steps PPO)
    ax1.plot(ts_ft, med_ft, color="#1E8449", linewidth=2.4, marker="o", markersize=4.5, label="Fine-tuning BC -> RL (PPO)")
    ax1.fill_between(ts_ft, med_ft - std_ft, med_ft + std_ft, color="#1E8449", alpha=0.16)
    ax1.axhline(
        met_bc["recompensa_media"],
        color="#E76F51",
        linestyle="--",
        linewidth=1.8,
        label=f"Baseline BC puro ({met_bc['recompensa_media']:.2f})",
    )

    arq_ppo_zero = BASE_DIR / "at-3a_eval_ppo.npz"
    if arq_ppo_zero.exists():
        d_ppo = np.load(arq_ppo_zero)
        masc = d_ppo["timesteps"] <= int(ts_ft[-1])
        ax1.plot(
            d_ppo["timesteps"][masc],
            d_ppo["results"].mean(axis=1)[masc],
            color="#1D6FA5",
            linestyle=":",
            linewidth=2.0,
            label="PPO do zero (primeiros 50k)",
        )
    ax1.set_xlabel("Timesteps Adicionais de Fine-Tuning (PPO)")
    ax1.set_ylabel("Recompensa Media por Episodio")
    ax1.set_title("Curva de Recompensa: Fine-Tuning BC -> RL (50.000 steps)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Painel 2: Comparacao quantitativa de BC, PID, RL e BC->RL
    nomes = tabela_df["abordagem"].tolist()
    x = np.arange(len(nomes))
    larg = 0.25
    ax2.bar(x - larg, tabela_df["recompensa_media"], width=larg, color="#1D6FA5", label="Recompensa Media")
    ax2.bar(x, tabela_df["velocidade_media_mps"], width=larg, color="#2A9D8F", label="Vel. Media (m/s)")
    ax2.bar(x + larg, tabela_df["taxa_conclusao_pct"] / 4.0, width=larg, color="#E9C46A", label="Conclusao (%) / 4")
    for idx_i, row in tabela_df.iterrows():
        ax2.text(idx_i - larg, row["recompensa_media"] + 0.4, f"{row['recompensa_media']:.1f}", ha="center", fontsize=7.5, fontweight="bold")
        ax2.text(idx_i, row["velocidade_media_mps"] + 0.4, f"{row['velocidade_media_mps']:.1f}", ha="center", fontsize=7.5)
        ax2.text(idx_i + larg, row["taxa_conclusao_pct"] / 4.0 + 0.4, f"{row['taxa_conclusao_pct']:.0f}%", ha="center", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(nomes, fontsize=8.3)
    ax2.set_ylim(0.0, 31.5)
    ax2.set_ylabel("Escala Combinada (Recompensa / m/s / Conclusao/4)")
    ax2.set_title("Comparacao de Paradigmas: PID vs BC vs RL vs BC->RL (20 eps)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8.2, loc="upper right", ncol=2)

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--ft-timesteps", type=int, default=50000)
    parser.add_argument("--n-envs", type=int, default=min(8, max(2, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()
    if args.auto:
        matplotlib.use("Agg")

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    arq_ppo = BASE_DIR / "at-3a_ppo_best.zip"
    arq_dqn = BASE_DIR / "at-3a_dqn_best.zip"
    arq_csv_3a = BASE_DIR / "at-3a_avaliacao_20eps.csv"
    if not (arq_ppo.exists() and arq_dqn.exists() and arq_csv_3a.exists()):
        subprocess.run([sys.executable, str(BASE_DIR / "ex3a.py"), "--auto"], check=True)

    df_3a = pd.read_csv(arq_csv_3a)
    row_ppo = df_3a[df_3a["algoritmo"] == "PPO"].iloc[0]
    row_dqn = df_3a[df_3a["algoritmo"] == "DQN"].iloc[0]
    if float(row_ppo["recompensa_media"]) >= float(row_dqn["recompensa_media"]):
        melhor_nome_rl = "RL (PPO - Ex 3A)"
        modelo_rl_melhor = PPO.load(str(arq_ppo))
        tempo_rl_s = float(row_ppo["tempo_treino_s"])
    else:
        melhor_nome_rl = "RL (DQN - Ex 3A)"
        modelo_rl_melhor = DQN.load(str(arq_dqn))
        tempo_rl_s = float(row_dqn["tempo_treino_s"])

    print(f"=== AT - Exercicio 3B: Comparacao PID vs BC vs {melhor_nome_rl} + Fine-Tuning BC->RL ({args.ft_timesteps} steps) ===")

    # 1) Avaliacao do controlador classico PID + Regras (20 episodios)
    agente_pid = AgentePIDHighway(vel_alvo_mps=25.0)
    met_pid = avaliar_agente_custom(
        lambda env, obs: agente_pid.prever(env),
        reset_fn=agente_pid.reset,
        n_episodios=args.eval_episodes,
        seed_base=200,
    )

    # 2) Coleta de demonstracoes e treinamento do Behavioral Cloning (BC) no highway-v0
    t_col = time.perf_counter()
    xs_bc, ys_bc = coletar_dataset_bc(modelo_rl_melhor, n_episodios=95, seed_base=500)
    tempo_coleta = time.perf_counter() - t_col
    modelo_bc, acc_val_bc, tempo_treino_bc = treinar_bc(xs_bc, ys_bc, epocas=40, batch_size=128, lr=2e-3, seed=42)
    tempo_total_bc = tempo_coleta + tempo_treino_bc
    torch.save(modelo_bc.state_dict(), BASE_DIR / "at-3b_bc_weights.pt")

    met_bc = avaliar_agente_custom(
        lambda env, obs: modelo_bc.prever_acao(obs),
        n_episodios=args.eval_episodes,
        seed_base=200,
    )

    # 3) Avaliacao do melhor agente RL do Item A nos mesmos 20 episodios
    met_rl = avaliar_modelo_sb3(modelo_rl_melhor, n_episodios=args.eval_episodes, seed_base=200)

    # 4) Fine-tuning BC -> RL: inicializa PPO com pesos exatos do BC e treina por +50.000 steps
    n_envs = int(args.n_envs)
    dir_ft = BASE_DIR / "logs_ex3b_bc_rl"
    dir_ft.mkdir(parents=True, exist_ok=True)
    vec_ft = criar_vec_env(n_envs, seed_base=80)
    eval_env_ft = DummyVecEnv([fabrica_env_highway(902)])
    cb_ft = EvalCallback(
        eval_env_ft,
        best_model_save_path=str(dir_ft),
        log_path=str(dir_ft),
        eval_freq=max(250, 5000 // n_envs),
        n_eval_episodes=8,
        deterministic=True,
        verbose=0,
    )

    modelo_ft = PPO(
        "MlpPolicy",
        vec_ft,
        policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "activation_fn": torch.nn.Tanh},
        learning_rate=3e-4,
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
    transferir_pesos_bc_para_ppo(modelo_bc, modelo_ft)
    met_ft_antes = avaliar_modelo_sb3(modelo_ft, n_episodios=args.eval_episodes, seed_base=200)

    t0_ft = time.perf_counter()
    modelo_ft.learn(total_timesteps=int(args.ft_timesteps), callback=cb_ft)
    tempo_ft = time.perf_counter() - t0_ft
    vec_ft.close()
    eval_env_ft.close()

    arq_best_ft = dir_ft / "best_model.zip"
    modelo_ft_best = PPO.load(str(arq_best_ft if arq_best_ft.exists() else modelo_ft))
    caminho_ft_final = BASE_DIR / "at-3b_bc_rl_best.zip"
    modelo_ft_best.save(str(caminho_ft_final))

    arq_eval_ft = BASE_DIR / "at-3b_eval_bc_rl.npz"
    np.savez(arq_eval_ft, **dict(np.load(dir_ft / "evaluations.npz")))
    met_ft_depois = avaliar_modelo_sb3(modelo_ft_best, n_episodios=args.eval_episodes, seed_base=200)

    linhas = [
        {
            "abordagem": "PID (Classico)",
            "recompensa_media": round(met_pid["recompensa_media"], 3),
            "recompensa_std": round(met_pid["recompensa_std"], 3),
            "taxa_colisoes_pct": round(met_pid["taxa_colisoes_pct"], 2),
            "velocidade_media_mps": round(met_pid["velocidade_media_mps"], 2),
            "taxa_conclusao_pct": round(met_pid["taxa_conclusao_pct"], 2),
            "tempo_treino_s": 0.0,
            "complexidade": "Baixa (ganhos analiticos + regras)",
        },
        {
            "abordagem": "BC (Imitacao)",
            "recompensa_media": round(met_bc["recompensa_media"], 3),
            "recompensa_std": round(met_bc["recompensa_std"], 3),
            "taxa_colisoes_pct": round(met_bc["taxa_colisoes_pct"], 2),
            "velocidade_media_mps": round(met_bc["velocidade_media_mps"], 2),
            "taxa_conclusao_pct": round(met_bc["taxa_conclusao_pct"], 2),
            "tempo_treino_s": round(tempo_total_bc, 2),
            "complexidade": "Media (dataset perito + MLP)",
        },
        {
            "abordagem": melhor_nome_rl,
            "recompensa_media": round(met_rl["recompensa_media"], 3),
            "recompensa_std": round(met_rl["recompensa_std"], 3),
            "taxa_colisoes_pct": round(met_rl["taxa_colisoes_pct"], 2),
            "velocidade_media_mps": round(met_rl["velocidade_media_mps"], 2),
            "taxa_conclusao_pct": round(met_rl["taxa_conclusao_pct"], 2),
            "tempo_treino_s": round(tempo_rl_s, 2),
            "complexidade": "Alta (interacao 100k + sintonia RL)",
        },
        {
            "abordagem": "BC -> RL (PPO +50k)",
            "recompensa_media": round(met_ft_depois["recompensa_media"], 3),
            "recompensa_std": round(met_ft_depois["recompensa_std"], 3),
            "taxa_colisoes_pct": round(met_ft_depois["taxa_colisoes_pct"], 2),
            "velocidade_media_mps": round(met_ft_depois["velocidade_media_mps"], 2),
            "taxa_conclusao_pct": round(met_ft_depois["taxa_conclusao_pct"], 2),
            "tempo_treino_s": round(tempo_total_bc + tempo_ft, 2),
            "complexidade": "Alta (pre-treino BC + PPO 50k)",
        },
    ]

    df_comp = pd.DataFrame(linhas)
    caminho_csv = BASE_DIR / "at-3b_comparacao_bc_pid_rl.csv"
    caminho_fig = BASE_DIR / "at-3b_finetuning_bc_rl.png"
    df_comp.to_csv(caminho_csv, index=False)
    plotar_comparacao_e_finetuning(arq_eval_ft, met_bc, df_comp, caminho_fig)

    delta_rec = met_ft_depois["recompensa_media"] - met_bc["recompensa_media"]
    delta_col = met_ft_depois["taxa_colisoes_pct"] - met_bc["taxa_colisoes_pct"]

    print(f"Dataset BC coletado : {len(xs_bc)} transicoes | Acuracia validacao BC: {acc_val_bc:.2f}% | Tempo treino BC: {tempo_treino_bc:.2f} s")
    print(f"Verificacao init PPO: recompensa passo 0 = {met_ft_antes['recompensa_media']:.3f} (BC={met_bc['recompensa_media']:.3f})")
    print("\nAbordagem           | Recompensa | Colisoes (%) | Vel. Media (m/s) | Conclusao (%) | Tempo (s) | Complexidade")
    print("----------------------------------------------------------------------------------------------------------------------------")
    for r in linhas:
        print(
            f"{r['abordagem']:<19} | {r['recompensa_media']:>10.3f} | {r['taxa_colisoes_pct']:>12.1f} | "
            f"{r['velocidade_media_mps']:>16.2f} | {r['taxa_conclusao_pct']:>13.1f} | "
            f"{r['tempo_treino_s']:>9.2f} | {r['complexidade']}"
        )
    print(
        f"\nGanho Fine-Tuning BC -> RL (+{args.ft_timesteps} steps): "
        f"Recompensa {delta_rec:+.3f} | Colisoes {delta_col:+.1f} pp"
    )

    registrar_metricas_json(
        "ex3b",
        {
            "n_amostras_bc": int(len(xs_bc)),
            "acuracia_val_bc_pct": round(acc_val_bc, 2),
            "tempo_coleta_bc_s": round(tempo_coleta, 2),
            "tempo_treino_bc_s": round(tempo_treino_bc, 2),
            "tempo_finetuning_s": round(tempo_ft, 2),
            "ft_recompensa_passo0": round(met_ft_antes["recompensa_media"], 3),
            "delta_recompensa_ft": round(delta_rec, 3),
            "delta_colisoes_pp": round(delta_col, 2),
            "tabela": linhas,
        },
    )
    print(f"Arquivos salvos: {caminho_fig.name}, {caminho_csv.name}, {caminho_ft_final.name}")


if __name__ == "__main__":
    main()
