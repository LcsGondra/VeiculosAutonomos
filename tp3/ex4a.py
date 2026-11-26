import argparse
import gymnasium as gym
import highway_env
import matplotlib
import numpy as np
import pandas as pd
from simple_pid import PID
from utils import BASE_DIR


try:
    gym.register_envs(highway_env)
except Exception:
    pass


# Cria ambiente highway-v0 com acoes continuas [aceleracao, steering]
def criar_ambiente_highway(veiculos=0, duracao=60, render_mode=None):
    config = {
        "action": {
            "type": "ContinuousAction",
            "acceleration_range": [-5.0, 5.0],
            "steering_range": [-np.pi / 3, np.pi / 3],
            "longitudinal": True,
            "lateral": True,
            "clip": True,
        },
        "lanes_count": 4,
        "vehicles_count": int(veiculos),
        "controlled_vehicles": 1,
        "initial_lane_id": 1,
        "duration": int(duracao),
        "ego_spacing": 3,
        "vehicles_density": 1.0,
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "offroad_terminal": False,
    }
    return gym.make("highway-v0", config=config, render_mode=render_mode)


def normalizar_angulo(a):
    return float(np.arctan2(np.sin(a), np.cos(a)))


def medir_desvio(env, indice_referencia):
    base = env.unwrapped
    carro = base.vehicle
    faixa = base.road.network.get_lane(indice_referencia)
    s, lateral = faixa.local_coordinates(carro.position)
    heading = normalizar_angulo(carro.heading - faixa.heading_at(s))
    return float(s), float(lateral), heading, faixa


# Aplica perturbacao inicial controlada para avaliar resposta transitoria do PID
def perturbar_veiculo(env, deslocamento=0.65, angulo_graus=2.0):
    base = env.unwrapped
    carro = base.vehicle
    faixa = base.road.network.get_lane(carro.lane_index)
    s, _ = faixa.local_coordinates(carro.position)
    carro.position = faixa.position(s, deslocamento)
    carro.heading = faixa.heading_at(s) + np.deg2rad(angulo_graus)
    return carro.lane_index


# Executa episodio de manutencao de faixa com dois controladores simple-pid (lateral + velocidade)
def rodar_pid(
    env,
    ganhos=(0.14, 0.002, 0.06),
    passos=200,
    seed=1,
    velocidade_alvo=22.0,
    perturbacao=True,
    deslocamento=0.65,
    angulo_graus=2.0,
):
    env.reset(seed=int(seed))
    base = env.unwrapped
    indice_ref = base.vehicle.lane_index
    if perturbacao:
        perturbar_veiculo(env, deslocamento=deslocamento, angulo_graus=angulo_graus)
    dt = 1.0 / base.config["policy_frequency"]

    # output_limits=(-0.8, 0.8) atua como mecanismo anti-windup por clamping do termo integral
    pid_lateral = PID(
        ganhos[0],
        ganhos[1],
        ganhos[2],
        setpoint=0.0,
        sample_time=None,
        output_limits=(-0.8, 0.8),
    )
    pid_velocidade = PID(
        0.15,
        0.015,
        0.01,
        setpoint=float(velocidade_alvo),
        sample_time=None,
        output_limits=(-1.0, 1.0),
    )

    dados = {"tempo": [], "desvio": [], "velocidade": [], "heading": [], "steering": [], "aceleracao": []}
    for k in range(passos):
        carro = base.vehicle
        _, lateral, heading, _ = medir_desvio(env, indice_ref)
        steering = float(pid_lateral(lateral, dt=dt))
        aceleracao = float(pid_velocidade(carro.speed, dt=dt))
        env.step(np.array([aceleracao, steering], dtype=np.float32))
        dados["tempo"].append((k + 1) * dt)
        dados["desvio"].append(lateral)
        dados["velocidade"].append(float(carro.speed))
        dados["heading"].append(heading)
        dados["steering"].append(steering)
        dados["aceleracao"].append(aceleracao)
        if base.vehicle.crashed:
            break

    for chave in dados:
        dados[chave] = np.asarray(dados[chave], dtype=np.float64)
    dados["colisao"] = bool(base.vehicle.crashed)
    dados["fora_pista"] = not bool(base.vehicle.on_road)
    return dados


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    args = parser.parse_args()

    if args.auto:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configuracoes = {
        "Conservador (0.04, 0.000, 0.02)": (0.04, 0.000, 0.02),
        "Equilibrado (0.14, 0.002, 0.06)": (0.14, 0.002, 0.06),
        "Subamortecido (0.24, 0.004, 0.02)": (0.24, 0.004, 0.02),
    }

    respostas = {}
    escores = {}
    for nome, ganhos in configuracoes.items():
        env = criar_ambiente_highway(veiculos=0, duracao=60)
        try:
            d = rodar_pid(env, ganhos=ganhos, passos=200, seed=360, deslocamento=0.65, angulo_graus=2.0)
        finally:
            env.close()
        respostas[nome] = d
        mae = float(np.mean(np.abs(d["desvio"])))
        maximo = float(np.max(np.abs(d["desvio"])))
        dp = float(np.std(d["desvio"]))
        escores[nome] = mae + 0.15 * dp + 0.05 * maximo

    melhor_nome = min(escores, key=escores.get)
    melhores_ganhos = configuracoes[melhor_nome]

    # Avalia 3 episodios com perturbacoes iniciais distintas (controladas por seed) para testar robustez
    cenarios_ep = [
        (1, 361, 0.50, 1.5),
        (2, 362, 0.65, -2.0),
        (3, 363, 0.85, 2.5),
    ]
    metricas_ep = []
    for ep, seed, desl, ang in cenarios_ep:
        env = criar_ambiente_highway(veiculos=0, duracao=60)
        try:
            d = rodar_pid(env, ganhos=melhores_ganhos, passos=200, seed=seed, deslocamento=desl, angulo_graus=ang)
        finally:
            env.close()
        metricas_ep.append(
            {
                "episodio": ep,
                "perturbacao_m": desl,
                "heading_ini_deg": ang,
                "steps": len(d["desvio"]),
                "desvio_medio_abs_m": round(float(np.mean(np.abs(d["desvio"]))), 4),
                "desvio_max_abs_m": round(float(np.max(np.abs(d["desvio"]))), 4),
                "desvio_padrao_m": round(float(np.std(d["desvio"])), 4),
                "vel_media_ms": round(float(np.mean(d["velocidade"])), 2),
                "colisao": int(d["colisao"]),
            }
        )

    caminho_csv = BASE_DIR / "tp3-4a_episodios.csv"
    pd.DataFrame(metricas_ep).to_csv(caminho_csv, index=False)

    print("=== TP3 - Exercicio 4A: Controle PID de Manutencao de Faixa (highway-v0) ===")
    print("\n1. Comparacao de Sintonias (Kp, Ki, Kd):")
    print(f"{'Configuracao':<35} | {'MAE (m)':>9} | {'Max (m)':>9} | {'DP (m)':>9} | {'Escore':>9}")
    print("-" * 82)
    for nome, d in respostas.items():
        mae = float(np.mean(np.abs(d["desvio"])))
        mx = float(np.max(np.abs(d["desvio"])))
        dp = float(np.std(d["desvio"]))
        print(f"{nome:<35} | {mae:>9.4f} | {mx:>9.4f} | {dp:>9.4f} | {escores[nome]:>9.4f}")

    print(f"\nMelhor sintonia selecionada: {melhor_nome}")
    print("\n2. Avaliacao em 3 Episodios de 200 Steps:")
    print(f"{'Ep':<4} | {'Perturb.':>11} | {'Steps':>5} | {'Desvio Medio (m)':>16} | {'Desvio Max (m)':>14} | {'DP (m)':>8} | {'Vel (m/s)':>9} | {'Colisao':>7}")
    print("-" * 96)
    for m in metricas_ep:
        pert_str = f"{m['perturbacao_m']:.2f}m/{m['heading_ini_deg']:+.1f}°"
        print(
            f"{m['episodio']:<4} | {pert_str:>11} | {m['steps']:>5} | {m['desvio_medio_abs_m']:>16.4f} | "
            f"{m['desvio_max_abs_m']:>14.4f} | {m['desvio_padrao_m']:>8.4f} | {m['vel_media_ms']:>9.2f} | {m['colisao']:>7d}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    cores = ["#0275D8", "#2E8B57", "#D9534F"]
    for (nome, d), cor in zip(respostas.items(), cores):
        axes[0].plot(d["tempo"], d["desvio"], label=nome, color=cor, lw=2.0)
        axes[1].plot(d["tempo"], d["desvio"], label=nome, color=cor, lw=2.0)
    axes[0].axhline(0.0, color="black", linestyle="--", lw=1.0, alpha=0.7)
    axes[0].set_title("Resposta Completa (0 a 40 s)", fontweight="bold")
    axes[0].set_xlabel("Tempo (s)")
    axes[0].set_ylabel("Desvio Lateral (m)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8.5)

    axes[1].axhline(0.0, color="black", linestyle="--", lw=1.0, alpha=0.7)
    axes[1].set_xlim(0.0, 10.0)
    axes[1].set_title("Zoom no Regime Transitorio (0 a 10 s)", fontweight="bold")
    axes[1].set_xlabel("Tempo (s)")
    axes[1].set_ylabel("Desvio Lateral (m)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.suptitle("TP3-4A: Resposta do Controlador PID (Desvio Lateral vs Tempo)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    caminho_fig = BASE_DIR / "tp3-4a_sintonia_pid.png"
    fig.savefig(caminho_fig, dpi=150, bbox_inches="tight")

    # Fenomeno de Integral Wind-up e prevencao:
    # - O wind-up integral ocorre quando o atuador de direcao ou aceleracao atinge saturacao fisica
    #   (ex: |steering| = 1.0) enquanto o erro persiste; o integrador continua acumulando erro,
    #   gerando overshoot severo e oscilacao quando o sistema finalmente cruza o setpoint.
    # - Prevencao: (1) clamping do termo integral via `output_limits` no simple-pid,
    #   (2) integracao condicional (pausar I quando atuador estiver saturado) e (3) back-calculation.
    print(f"\nArquivos salvos: {caminho_fig.name}, {caminho_csv.name}")

    if args.auto:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
