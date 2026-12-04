import argparse
import time
import cv2
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from utils import (
    BASE_DIR,
    ControladorPIDMetaDrive,
    DetectorFaixasBEV,
    DetectorTrafegoYOLO,
    EstimadorFluxoOpticoLK,
    PlanejadorSplineMudancaFaixa,
    capturar_layout_topdown,
    criar_ambiente_metadrive,
    criar_painel_opencv,
    extrair_frame_bgr,
    normalizar_angulo,
    registrar_metricas_json,
    verificar_colisao_metadrive,
)


# ======================================================================================
# ARQUITETURA MODULAR PERCEPCAO - PLANEJAMENTO - EXECUCAO NO METADRIVE (EXERCICIO 1B)
# ======================================================================================
# Integra os modulos dos TPs anteriores em malha fechada por 3 episodios de 300 steps:
#   1. Percepcao:
#      - Detector de faixas BEV + HLS + Sobel X + HoughLinesP (TP1 Q3): estima desvio
#        lateral em metros e raio de curvatura da via em metros a cada frame.
#      - Detector YOLOv8n (TP2 Q4): identifica veiculos e pedestres no corredor frontal.
#      - Fluxo optico Lucas-Kanade sobre keypoints Shi-Tomasi (TP2 Q3b): desenha vetores
#        de deslocamento e estima velocidade ego / divergencia relativa de obstaculos.
#   2. Planejamento:
#      - Spline cubica C1 (scipy.interpolate.CubicSpline, TP3 Q4b) para mudanca de faixa
#        suave quando obstaculo frontal e detectado pelo YOLO ou gatilho de teste.
#   3. Execucao:
#      - Controlador PID lateral e longitudinal (simple-pid, TP3 Q4a).
# ======================================================================================


# Desenha diagrama de blocos profissional da arquitetura com latencias reais medidas
def gerar_diagrama_blocos(latencias_medias, caminho_saida):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    blocos = [
        (0.3, 3.6, 2.2, 1.55, "CAMERA RGB\nMetaDrive\n640x360 BGR", "#DCEAF7"),
        (
            2.95,
            3.6,
            2.75,
            1.55,
            f"PERCEPCAO\nBEV Faixas: {latencias_medias['faixas_ms']:.1f} ms\n"
            f"YOLOv8n: {latencias_medias['yolo_ms']:.1f} ms\n"
            f"Shi-Tomasi+LK: {latencias_medias['fluxo_ms']:.1f} ms",
            "#DDF1E8",
        ),
        (
            6.15,
            3.6,
            2.25,
            1.55,
            "FUSAO / ESTADO\nDesvio (m), Curvatura,\nObjetos, Vel. LK",
            "#FFF0D8",
        ),
        (
            8.85,
            3.6,
            2.05,
            1.55,
            f"PLANEJAMENTO\nSpline Cubica C1\n({latencias_medias['planejamento_ms']:.2f} ms)",
            "#FCE3E3",
        ),
        (
            11.30,
            3.6,
            1.90,
            1.55,
            f"EXECUCAO\nPID Lateral/Vel.\n({latencias_medias['controle_ms']:.2f} ms)",
            "#E9E2F7",
        ),
    ]

    for x, y, w, h, texto, cor in blocos:
        caixa = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.10,rounding_size=0.12",
            facecolor=cor,
            edgecolor="#2C3E50",
            linewidth=1.5,
        )
        ax.add_patch(caixa)
        ax.text(x + w * 0.5, y + h * 0.5, texto, ha="center", va="center", fontsize=8.8, fontweight="bold")

    for x1, x2 in [(2.55, 2.90), (5.75, 6.10), (8.45, 8.80), (10.95, 11.25)]:
        ax.add_patch(
            FancyArrowPatch((x1, 4.38), (x2, 4.38), arrowstyle="-|>", mutation_scale=15, linewidth=1.6, color="#2C3E50")
        )

    ax.add_patch(
        FancyArrowPatch(
            (12.25, 3.50),
            (1.40, 3.50),
            connectionstyle="arc3,rad=-0.26",
            arrowstyle="-|>",
            mutation_scale=15,
            linewidth=1.5,
            color="#1F618D",
        )
    )
    ax.text(
        6.8,
        1.45,
        f"Malha Fechada MetaDrive (step={latencias_medias['simulador_ms']:.1f} ms | "
        f"pipeline total={latencias_medias['total_ms']:.1f} ms -> {1000.0 / max(latencias_medias['total_ms'], 0.1):.1f} FPS)",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#1B3A57",
    )
    ax.text(
        6.8,
        0.75,
        f"Gargalo identificado: {latencias_medias['gargalo']} "
        f"({latencias_medias['gargalo_pct']:.1f}% do tempo de computacao do agente)",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#B03A2E",
        fontweight="bold",
    )
    ax.set_title("Arquitetura Modular Percepcao-Planejamento-Execucao (Exercicio 1B)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=170, bbox_inches="tight")
    plt.close(fig)


# Gera grafico de latencia por modulo e serie temporal ao longo dos 3 episodios
def plotar_latencia_modulos(df_steps, df_eps, caminho_saida):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))

    modulos = ["Faixas BEV", "YOLOv8n", "Fluxo LK", "Spline", "PID", "Simulador"]
    colunas = [
        "lat_faixas_ms",
        "lat_yolo_ms",
        "lat_fluxo_ms",
        "lat_planejamento_ms",
        "lat_controle_ms",
        "lat_simulador_ms",
    ]
    medias = [float(df_steps[c].mean()) for c in colunas]
    cores = ["#2A9D8F", "#E76F51", "#E9C46A", "#457B9D", "#6C757D", "#264653"]

    barras = ax1.bar(modulos, medias, color=cores, edgecolor="#222222", linewidth=0.7)
    for b, v in zip(barras, medias):
        ax1.text(b.get_x() + b.get_width() * 0.5, v + 0.5, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylabel("Latencia Media (ms/step)")
    ax1.set_title("Latencia Media por Modulo (3 Episodios x 300 Steps)")
    ax1.grid(axis="y", alpha=0.25)

    x = np.arange(len(df_steps))
    ax2.plot(x, df_steps["lat_total_ms"], label="Pipeline Total", color="#1D3557", linewidth=1.1)
    ax2.plot(x, df_steps["lat_yolo_ms"], label="YOLOv8n (Gargalo)", color="#E76F51", linewidth=1.0, alpha=0.88)
    ax2.plot(x, df_steps["lat_faixas_ms"], label="Faixas BEV", color="#2A9D8F", linewidth=0.9, alpha=0.85)
    ax2.axhline(33.3, color="#B03A2E", linestyle="--", linewidth=1.0, label="Deadline 30 FPS (33.3 ms)")
    ax2.set_xlabel("Step acumulado (3 episodios)")
    ax2.set_ylabel("Latencia (ms)")
    ax2.set_title("Evolucao Temporal da Latencia por Step")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=170)
    plt.close(fig)


# Executa agente modular em 3 episodios de 300 steps com rotas procedurais e trafego ativo
def executar_pipeline_integrado(episodios=3, steps_ep=300, seed_base=101):
    detector_faixas = DetectorFaixasBEV(largura_faixa_m=3.5, comprimento_bev_m=30.0)
    detector_yolo = DetectorTrafegoYOLO(imgsz=480, conf=0.22)

    registros_steps = []
    registros_eps = []
    pares_painel = []

    for idx_ep in range(int(episodios)):
        seed = int(seed_base + idx_ep)
        env = criar_ambiente_metadrive(
            mapa=4,
            render=False,
            horizonte=steps_ep + 100,
            semente=seed,
            trafego=0.14,
            resolucao=(640, 360),
            out_of_road_done=False,
            crash_done=False,
        )
        try:
            obs, _ = env.reset(seed=seed)
            dt = float(env.config.get("decision_repeat", 5)) * float(env.config.get("physics_world_step_size", 0.02))
            frame0 = extrair_frame_bgr(obs)
            if idx_ep == 0:
                detector_yolo.warmup(frame0)

            fluxo_lk = EstimadorFluxoOpticoLK(max_corners=180, min_amostras_cal=20)
            planejador = PlanejadorSplineMudancaFaixa(comprimento_m=38.0)
            controlador = ControladorPIDMetaDrive(vel_alvo_mps=10.5, kp_lat=0.22, ki_lat=0.002, kd_lat=0.08)

            dist_total = 0.0
            colisoes_ep = 0
            em_colisao_ant = False
            mudanca_iniciada = False
            gatilho_mudanca = "nenhum"
            passos_faixa_valida = 0
            erros_vel_lk = []
            desvios_bev_abs = []
            raios_curv = []
            steps_exec = 0

            for step in range(int(steps_ep)):
                t_inicio = time.perf_counter()
                frame_bgr = extrair_frame_bgr(obs)
                vel_real = float(getattr(env.agent, "speed", 0.0))

                # 1A) Percepcao de faixas (BEV + HLS + Sobel + Hough + desvio em metros + curvatura)
                res_faixas = detector_faixas.detectar(frame_bgr)
                if res_faixas["valido"]:
                    passos_faixa_valida += 1
                    desvios_bev_abs.append(abs(res_faixas["desvio_m"]))
                    raios_curv.append(res_faixas["raio_curvatura_m"])

                # 1B) Percepcao de obstaculos via YOLOv8n
                res_yolo = detector_yolo.detectar(frame_bgr, frame_vis=res_faixas["overlay_bgr"])

                # 1C) Fluxo optico Lucas-Kanade sobre keypoints Shi-Tomasi desenhando vetores
                res_lk = fluxo_lk.atualizar(frame_bgr, dt=dt, vel_ref_mps=vel_real, frame_vis=res_yolo["overlay_bgr"])
                if res_lk["vel_est_mps"] is not None:
                    erros_vel_lk.append(abs(res_lk["vel_est_mps"] - vel_real))

                # 2) Planejamento de trajetoria por spline cubica C1
                t_plan = time.perf_counter()
                faixa_atual = env.agent.lane
                s_ego, lat_geo_m = faixa_atual.local_coordinates(env.agent.position)
                heading_faixa = float(faixa_atual.heading_theta_at(s_ego))
                erro_heading = normalizar_angulo(float(env.agent.heading_theta) - heading_faixa)

                # Fusao do desvio visual BEV com referencia geometrica da faixa para controle estavel em curvas
                desvio_vis_clip = float(np.clip(res_faixas["desvio_m"], -1.2, 1.2))
                offset_medido_m = 0.30 * desvio_vis_clip + 0.70 * float(lat_geo_m) if res_faixas["valido"] else float(lat_geo_m)

                # Verifica distancia real de veiculo a frente na mesma faixa para seguranca longitudinal e mudanca de faixa
                dist_frontal_sim = float("inf")
                conflito_lat = False
                for outro in env.engine.traffic_manager.vehicles:
                    if outro is env.agent:
                        continue
                    rel_pos = np.asarray(outro.position[:2]) - np.asarray(env.agent.position[:2])
                    dir_ego = np.array([np.cos(env.agent.heading_theta), np.sin(env.agent.heading_theta)])
                    lat_ego = np.array([-dir_ego[1], dir_ego[0]])
                    proj_f = float(np.dot(rel_pos, dir_ego))
                    proj_l = abs(float(np.dot(rel_pos, lat_ego)))
                    if 0.0 < proj_f < dist_frontal_sim and proj_l < 2.6:
                        dist_frontal_sim = proj_f
                    if -2.0 < proj_f < 16.0 and 2.2 <= proj_l <= 5.5 and np.linalg.norm(rel_pos) < 12.0:
                        conflito_lat = True

                risco_ativo = res_yolo["risco_frontal"] or res_yolo["pedestre_proximo"] or (dist_frontal_sim < 26.0)
                risco_critico = (
                    res_yolo["pedestre_proximo"]
                    or res_yolo["risco_severo_visual"]
                    or conflito_lat
                    or (dist_frontal_sim < 17.5)
                )

                if not mudanca_iniciada:
                    if risco_ativo and (not risco_critico) and step >= 35 and dist_frontal_sim > 18.0 and abs(erro_heading) < 0.08:
                        planejador.iniciar(offset_medido_m, deslocamento_m=0.85, comprimento_m=40.0)
                        mudanca_iniciada = True
                        gatilho_mudanca = "YOLO/obstaculo frontal"
                    elif step == 120 and (not risco_critico) and abs(erro_heading) < 0.08:
                        planejador.iniciar(offset_medido_m, deslocamento_m=0.85, comprimento_m=40.0)
                        mudanca_iniciada = True
                        gatilho_mudanca = "manobra spline programada"

                if planejador.ativo:
                    ref_lat_m = planejador.avancar(vel_real * dt)
                else:
                    ref_lat_m = 0.0
                erro_controle_m = offset_medido_m - ref_lat_m
                lat_plan_ms = (time.perf_counter() - t_plan) * 1000.0

                # 3) Execucao via controlador PID (lateral + longitudinal com frenagem preventiva)
                t_ctrl = time.perf_counter()
                vel_alvo = 8.5
                if risco_critico:
                    vel_alvo = 0.0
                elif risco_ativo:
                    vel_alvo = 3.5
                elif res_faixas["raio_curvatura_m"] < 140.0 or abs(erro_heading) > 0.12:
                    vel_alvo = 6.2
                vel_para_pid = (
                    res_lk["vel_est_mps"]
                    if (res_lk["vel_est_mps"] is not None and (res_lk["calibracao_r2"] or 0.0) >= 0.45)
                    else vel_real
                )
                steer, throttle = controlador.calcular(erro_controle_m, erro_heading, vel_para_pid, vel_alvo, dt)
                if risco_critico:
                    throttle = -1.0
                lat_ctrl_ms = (time.perf_counter() - t_ctrl) * 1000.0

                pos_ant = np.asarray(env.agent.position, dtype=float).copy()
                t_sim = time.perf_counter()
                obs, _, terminated, truncated, info = env.step(np.asarray([steer, throttle], dtype=np.float32))
                lat_sim_ms = (time.perf_counter() - t_sim) * 1000.0

                pos_dep = np.asarray(env.agent.position, dtype=float).copy()
                dist_step = float(np.linalg.norm(pos_dep[:2] - pos_ant[:2]))
                dist_total += dist_step

                col_atual = verificar_colisao_metadrive(info, env.agent)
                if col_atual and not em_colisao_ant:
                    colisoes_ep += 1
                em_colisao_ant = col_atual

                lat_total_ms = (time.perf_counter() - t_inicio) * 1000.0
                steps_exec += 1

                registros_steps.append(
                    {
                        "episodio": idx_ep + 1,
                        "seed": seed,
                        "step": step,
                        "faixa_valida": bool(res_faixas["valido"]),
                        "desvio_bev_m": round(res_faixas["desvio_m"], 4),
                        "raio_curvatura_m": round(res_faixas["raio_curvatura_m"], 2),
                        "yolo_deteccoes": int(res_yolo["contagem"]),
                        "yolo_risco_frontal": bool(res_yolo["risco_frontal"]),
                        "lk_keypoints": int(res_lk["n_rastreados"]),
                        "lk_fluxo_px_s": round(res_lk["fluxo_px_s"], 3),
                        "lk_vel_est_mps": round(res_lk["vel_est_mps"], 3) if res_lk["vel_est_mps"] is not None else np.nan,
                        "vel_real_mps": round(vel_real, 3),
                        "spline_ativa": bool(planejador.ativo),
                        "steering": round(steer, 4),
                        "throttle": round(throttle, 4),
                        "colisao": bool(col_atual),
                        "lat_faixas_ms": round(res_faixas["latencia_ms"], 3),
                        "lat_yolo_ms": round(res_yolo["latencia_ms"], 3),
                        "lat_fluxo_ms": round(res_lk["latencia_ms"], 3),
                        "lat_planejamento_ms": round(lat_plan_ms, 3),
                        "lat_controle_ms": round(lat_ctrl_ms, 3),
                        "lat_simulador_ms": round(lat_sim_ms, 3),
                        "lat_total_ms": round(lat_total_ms, 3),
                    }
                )

                # Captura evidencias visuais no episodio 1 (camera integrada, BEV, mascara e top-down)
                if idx_ep == 0 and step in (45, 135):
                    vis_cam = res_lk["overlay_bgr"].copy()
                    cv2.putText(
                        vis_cam,
                        f"Ep1 Step {step} | BEV d={res_faixas['desvio_m']:+.2f}m | R={res_faixas['raio_curvatura_m']:.0f}m | "
                        f"YOLO={res_yolo['contagem']} | LK={res_lk['n_rastreados']}",
                        (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    pares_painel.append((f"Camera Integrada (Step {step})", vis_cam))
                    if step == 45:
                        pares_painel.append(("Projecao BEV (Homografia)", res_faixas["bev_bgr"]))
                        pares_painel.append(("Mascara HLS + Sobel X (BEV)", res_faixas["mascara_bev"]))
                if idx_ep in (0, 1, 2) and step == steps_ep - 1:
                    td_bgr = capturar_layout_topdown(env, tamanho=(520, 520), scaling=2.0)
                    pares_painel.append((f"Layout Rota Top-Down (Ep {idx_ep + 1} | Seed {seed})", td_bgr))

                if terminated or truncated:
                    break

            df_ep_steps = pd.DataFrame([r for r in registros_steps if r["episodio"] == idx_ep + 1])
            registros_eps.append(
                {
                    "episodio": idx_ep + 1,
                    "seed": seed,
                    "steps": int(steps_exec),
                    "distancia_m": round(dist_total, 2),
                    "colisoes": int(colisoes_ep),
                    "taxa_colisao_ep": 1.0 if colisoes_ep > 0 else 0.0,
                    "lat_total_media_ms": round(float(df_ep_steps["lat_total_ms"].mean()), 2),
                    "lat_p95_ms": round(float(np.percentile(df_ep_steps["lat_total_ms"], 95)), 2),
                    "lat_faixas_ms": round(float(df_ep_steps["lat_faixas_ms"].mean()), 2),
                    "lat_yolo_ms": round(float(df_ep_steps["lat_yolo_ms"].mean()), 2),
                    "lat_fluxo_ms": round(float(df_ep_steps["lat_fluxo_ms"].mean()), 2),
                    "lat_plan_ms": round(float(df_ep_steps["lat_planejamento_ms"].mean()), 3),
                    "lat_ctrl_ms": round(float(df_ep_steps["lat_controle_ms"].mean()), 3),
                    "lat_sim_ms": round(float(df_ep_steps["lat_simulador_ms"].mean()), 2),
                    "deteccao_faixa_pct": round(100.0 * passos_faixa_valida / max(1, steps_exec), 1),
                    "desvio_bev_medio_m": round(float(np.mean(desvios_bev_abs)) if desvios_bev_abs else 0.0, 3),
                    "curvatura_mediana_m": round(float(np.median(raios_curv)) if raios_curv else 5000.0, 1),
                    "lk_mae_vel_mps": round(float(np.mean(erros_vel_lk)) if erros_vel_lk else 0.0, 3),
                    "gatilho_spline": gatilho_mudanca,
                }
            )
        finally:
            env.close()

    return pd.DataFrame(registros_steps), pd.DataFrame(registros_eps), pares_painel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    if args.auto:
        matplotlib.use("Agg")

    print("=== AT - Exercicio 1B: Arquitetura Modular no MetaDrive (3 episodios x 300 steps) ===")
    df_steps, df_eps, pares_painel = executar_pipeline_integrado(
        episodios=args.episodes, steps_ep=args.steps, seed_base=101
    )

    caminho_eps = BASE_DIR / "at-1b_episodios.csv"
    caminho_steps = BASE_DIR / "at-1b_steps_latencia.csv"
    caminho_lat = BASE_DIR / "at-1b_latencia_modulos.png"
    caminho_painel = BASE_DIR / "at-1b_percepcao_integrada.png"
    caminho_diag = BASE_DIR / "at-1b_diagrama_blocos.png"

    df_eps.to_csv(caminho_eps, index=False)
    df_steps.to_csv(caminho_steps, index=False)

    lat_modulos = {
        "faixas_ms": float(df_steps["lat_faixas_ms"].mean()),
        "yolo_ms": float(df_steps["lat_yolo_ms"].mean()),
        "fluxo_ms": float(df_steps["lat_fluxo_ms"].mean()),
        "planejamento_ms": float(df_steps["lat_planejamento_ms"].mean()),
        "controle_ms": float(df_steps["lat_controle_ms"].mean()),
        "simulador_ms": float(df_steps["lat_simulador_ms"].mean()),
        "total_ms": float(df_steps["lat_total_ms"].mean()),
    }
    comp_agente = {
        "YOLOv8n": lat_modulos["yolo_ms"],
        "Faixas BEV": lat_modulos["faixas_ms"],
        "Fluxo LK": lat_modulos["fluxo_ms"],
        "Planejamento Spline": lat_modulos["planejamento_ms"],
        "Controle PID": lat_modulos["controle_ms"],
    }
    soma_agente = max(sum(comp_agente.values()), 1e-6)
    gargalo_nome, gargalo_val = max(comp_agente.items(), key=lambda x: x[1])
    lat_modulos["gargalo"] = gargalo_nome
    lat_modulos["gargalo_pct"] = 100.0 * gargalo_val / soma_agente

    plotar_latencia_modulos(df_steps, df_eps, caminho_lat)
    gerar_diagrama_blocos(lat_modulos, caminho_diag)
    criar_painel_opencv(pares_painel[:6], caminho_painel, largura=460, altura=265, colunas=3)

    print("\nEp | Seed | Steps | Dist (m) | Colisoes | Lat Total (ms) | YOLO (ms) | Faixas (ms) | LK (ms) | Desvio BEV (m)")
    print("--------------------------------------------------------------------------------------------------------------")
    for _, r in df_eps.iterrows():
        print(
            f"{int(r['episodio']):>2} | {int(r['seed']):>4} | {int(r['steps']):>5} | {r['distancia_m']:>8.2f} | "
            f"{int(r['colisoes']):>8} | {r['lat_total_media_ms']:>14.2f} | {r['lat_yolo_ms']:>9.2f} | "
            f"{r['lat_faixas_ms']:>11.2f} | {r['lat_fluxo_ms']:>7.2f} | {r['desvio_bev_medio_m']:>14.3f}"
        )

    dist_media = float(df_eps["distancia_m"].mean())
    taxa_col = 100.0 * float(df_eps["taxa_colisao_ep"].mean())
    fps_medio = 1000.0 / max(lat_modulos["total_ms"], 1e-3)
    print(
        f"\nResumo 3 episodios : Distancia media={dist_media:.2f} m | Taxa colisao={taxa_col:.1f}% | "
        f"Latencia media={lat_modulos['total_ms']:.2f} ms ({fps_medio:.2f} FPS)"
    )
    print(f"Gargalo do agente  : {gargalo_nome} ({gargalo_val:.2f} ms = {lat_modulos['gargalo_pct']:.1f}% do agente)")

    registrar_metricas_json(
        "ex1b",
        {
            "episodios": int(len(df_eps)),
            "distancia_media_m": round(dist_media, 2),
            "taxa_colisao_pct": round(taxa_col, 2),
            "total_colisoes": int(df_eps["colisoes"].sum()),
            "lat_total_ms": round(lat_modulos["total_ms"], 2),
            "lat_p95_ms": round(float(np.percentile(df_steps["lat_total_ms"], 95)), 2),
            "fps_medio": round(fps_medio, 2),
            "lat_faixas_ms": round(lat_modulos["faixas_ms"], 2),
            "lat_yolo_ms": round(lat_modulos["yolo_ms"], 2),
            "lat_fluxo_ms": round(lat_modulos["fluxo_ms"], 2),
            "lat_planejamento_ms": round(lat_modulos["planejamento_ms"], 3),
            "lat_controle_ms": round(lat_modulos["controle_ms"], 3),
            "lat_simulador_ms": round(lat_modulos["simulador_ms"], 2),
            "gargalo": gargalo_nome,
            "gargalo_pct_agente": round(lat_modulos["gargalo_pct"], 2),
            "desvio_bev_medio_m": round(float(df_eps["desvio_bev_medio_m"].mean()), 3),
            "curvatura_mediana_m": round(float(df_eps["curvatura_mediana_m"].median()), 1),
            "deteccao_faixa_pct": round(float(df_eps["deteccao_faixa_pct"].mean()), 1),
        },
    )
    print(
        f"Arquivos salvos: {caminho_eps.name}, {caminho_steps.name}, {caminho_lat.name}, "
        f"{caminho_painel.name}, {caminho_diag.name}"
    )


if __name__ == "__main__":
    main()
