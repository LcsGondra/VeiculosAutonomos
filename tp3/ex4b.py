import argparse
import matplotlib
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from simple_pid import PID
from ex4a import criar_ambiente_highway
from utils import BASE_DIR


# Planeja trajetoria suave por spline cubica com condicoes de contorno tangentes as faixas
def planejar_spline(env, comprimento=70.0):
    base = env.unwrapped
    carro = base.vehicle
    origem, destino, numero = carro.lane_index
    alvo_numero = numero + 1 if numero < base.config["lanes_count"] - 1 else numero - 1
    indice_alvo = (origem, destino, alvo_numero)
    faixa_alvo = base.road.network.get_lane(indice_alvo)
    faixa_atual = base.road.network.get_lane(carro.lane_index)
    s0, _ = faixa_atual.local_coordinates(carro.position)

    x0, y0 = map(float, carro.position)
    x1, y1 = map(float, faixa_alvo.position(s0 + comprimento, 0.0))
    if x1 <= x0:
        raise ValueError("O ponto final da spline precisa estar a frente do veiculo.")

    # Derivadas nas extremidades garantem continuidade C1 de heading na entrada e saida da manobra
    m0 = float(np.tan(carro.heading))
    m1 = float(np.tan(faixa_alvo.heading_at(s0 + comprimento)))
    spline = CubicSpline([x0, x1], [y0, y1], bc_type=((1, m0), (1, m1)))
    return {
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "curva": spline,
        "indice_origem": carro.lane_index,
        "indice_alvo": indice_alvo,
        "faixa_alvo": faixa_alvo,
        "s0": float(s0),
    }


# Controlador seguidor de trajetoria combinando erro lateral e erro de heading com lookahead
def seguir_spline(env, plano, lookahead=4.0, passos=120, velocidade_alvo=20.0):
    base = env.unwrapped
    dt = 1.0 / base.config["policy_frequency"]
    pid_lateral = PID(0.09, 0.0, 0.05, setpoint=0.0, sample_time=None, output_limits=(-0.35, 0.35))
    pid_heading = PID(0.42, 0.0, 0.06, setpoint=0.0, sample_time=None, output_limits=(-0.45, 0.45))
    pid_velocidade = PID(0.12, 0.01, 0.005, setpoint=velocidade_alvo, sample_time=None, output_limits=(-1.0, 1.0))

    xs, ys, erros_lat, erros_head, tempos = [], [], [], [], []
    colisao = False
    fora_pista_steps = 0
    estavel = 0
    concluiu = False

    for k in range(passos):
        carro = base.vehicle
        x, y = map(float, carro.position)
        x_ref = float(np.clip(x + lookahead, plano["x0"], plano["x1"]))
        y_ref = float(plano["curva"](x_ref))
        heading_ref = float(np.arctan(plano["curva"](x_ref, 1)))

        erro_y = y - y_ref
        erro_h = float(np.arctan2(np.sin(carro.heading - heading_ref), np.cos(carro.heading - heading_ref)))

        u_y = float(pid_lateral(erro_y, dt=dt))
        u_h = float(pid_heading(erro_h, dt=dt))
        steering = float(np.clip(u_y + u_h, -1.0, 1.0))
        aceleracao = float(pid_velocidade(carro.speed, dt=dt))

        x_proj = float(np.clip(x, plano["x0"], plano["x1"]))
        xs.append(x)
        ys.append(y)
        erros_lat.append(abs(y - float(plano["curva"](x_proj))))
        erros_head.append(abs(np.rad2deg(erro_h)))
        tempos.append((k + 1) * dt)

        env.step(np.array([aceleracao, steering], dtype=np.float32))
        colisao = colisao or bool(base.vehicle.crashed)
        if not base.vehicle.on_road:
            fora_pista_steps += 1

        s_alvo, lat_alvo = plano["faixa_alvo"].local_coordinates(base.vehicle.position)
        e_alvo = float(
            np.arctan2(
                np.sin(base.vehicle.heading - plano["faixa_alvo"].heading_at(s_alvo)),
                np.cos(base.vehicle.heading - plano["faixa_alvo"].heading_at(s_alvo)),
            )
        )
        if abs(lat_alvo) < 0.25 and abs(e_alvo) < np.deg2rad(3.0) and x >= plano["x1"] - 4.0:
            estavel += 1
        else:
            estavel = 0
        if estavel >= 2:
            concluiu = True
            break
        if base.vehicle.crashed:
            break

    return {
        "x": np.asarray(xs, dtype=np.float64),
        "y": np.asarray(ys, dtype=np.float64),
        "erro_lat": np.asarray(erros_lat, dtype=np.float64),
        "erro_head_deg": np.asarray(erros_head, dtype=np.float64),
        "tempo": np.asarray(tempos, dtype=np.float64),
        "colisao": colisao,
        "fora_pista_steps": int(fora_pista_steps),
        "concluiu": concluiu,
        "duracao_s": len(tempos) * dt,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    args = parser.parse_args()

    if args.auto:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = criar_ambiente_highway(veiculos=3, duracao=60)
    try:
        env.reset(seed=364)
        plano = planejar_spline(env, comprimento=70.0)
        manobra = seguir_spline(env, plano, lookahead=4.0, passos=120, velocidade_alvo=20.0)
    finally:
        env.close()

    infracoes = int(manobra["colisao"]) + int(manobra["fora_pista_steps"] > 0)
    desvio_max_m = float(np.max(manobra["erro_lat"])) if len(manobra["erro_lat"]) else float("nan")
    desvio_med_m = float(np.mean(manobra["erro_lat"])) if len(manobra["erro_lat"]) else float("nan")
    heading_med_deg = float(np.mean(manobra["erro_head_deg"])) if len(manobra["erro_head_deg"]) else float("nan")

    registro = [
        {
            "veiculos_trafego": 3,
            "faixa_origem": plano["indice_origem"][2],
            "faixa_alvo": plano["indice_alvo"][2],
            "comprimento_spline_m": 70.0,
            "tempo_manobra_s": round(manobra["duracao_s"], 2),
            "desvio_max_spline_m": round(desvio_max_m, 4),
            "desvio_medio_spline_m": round(desvio_med_m, 4),
            "erro_heading_medio_graus": round(heading_med_deg, 3),
            "infracoes": infracoes,
            "concluiu": int(manobra["concluiu"]),
        }
    ]
    caminho_csv = BASE_DIR / "tp3-4b_manobra.csv"
    pd.DataFrame(registro).to_csv(caminho_csv, index=False)

    print("=== TP3 - Exercicio 4B: Planejamento por Spline Cubica e Seguimento em Trafego ===")
    print(f"Trafego no ambiente       : 3 veiculos | Faixa {plano['indice_origem'][2]} -> Faixa {plano['indice_alvo'][2]}")
    print(f"Tempo da manobra          : {manobra['duracao_s']:.2f} s (concluiu={manobra['concluiu']})")
    print(f"Desvio maximo da spline   : {desvio_max_m:.4f} m")
    print(f"Desvio medio da spline    : {desvio_med_m:.4f} m")
    print(f"Erro medio de heading     : {heading_med_deg:.3f} graus")
    print(f"Numero de infracoes       : {infracoes} (colisao={manobra['colisao']}, fora_pista_steps={manobra['fora_pista_steps']})")

    x_spline = np.linspace(plano["x0"], plano["x1"], 250)
    y_spline = plano["curva"](x_spline)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(x_spline, y_spline, "--", color="#0275D8", lw=2.2, label="Trajetoria Planejada (CubicSpline)")
    axes[0].plot(manobra["x"], manobra["y"], "-", color="#2E8B57", lw=2.4, label="Trajetoria Executada (Real)")
    axes[0].scatter([plano["x0"], plano["x1"]], [plano["y0"], plano["y1"]], color="#D9534F", zorder=5, label="Inicio / Alvo")
    axes[0].set_title("Trajetoria 2D: Planejada vs Executada", fontweight="bold")
    axes[0].set_xlabel("Posicao Longitudinal X (m)")
    axes[0].set_ylabel("Posicao Lateral Y (m)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(manobra["tempo"], manobra["erro_lat"], color="#D9534F", lw=2.0, label="Erro Lateral |y - y_spline| (m)")
    axes[1].set_title("Erro de Seguimento da Spline ao Longo do Tempo", fontweight="bold")
    axes[1].set_xlabel("Tempo (s)")
    axes[1].set_ylabel("Erro Lateral (m)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle("TP3-4B: Mudanca de Faixa por Spline Cubica com 3 Veiculos em Trafego", fontsize=13, fontweight="bold")
    fig.tight_layout()
    caminho_fig = BASE_DIR / "tp3-4b_trajetoria_2d.png"
    fig.savefig(caminho_fig, dpi=150, bbox_inches="tight")

    # Limitacoes do planejamento local sem predicao de outros agentes:
    # - A spline cubica e gerada de forma puramente geometrica e estatica entre a posicao atual e a
    #   faixa alvo, sem estimar a trajetoria futura (velocidade e intencao) dos veiculos vizinhos.
    # - Caso um veiculo na faixa adjacente acelere ou freie bruscamente durante a janela da manobra,
    #   o seguidor nao replaneja nem verifica Time-to-Collision (TTC) / gap seguro dinamicamente.
    print(f"\nArquivos salvos: {caminho_fig.name}, {caminho_csv.name}")

    if args.auto:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
