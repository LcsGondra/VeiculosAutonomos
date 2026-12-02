import argparse
import time
import cv2
import matplotlib
import numpy as np
import pandas as pd
from utils import (
    BASE_DIR,
    ControladorPIDMetaDrive,
    DetectorFaixasBEV,
    DetectorTrafegoYOLO,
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
# EXERCICIO 4A: AGENTE AUTONOMO FINAL INTEGRADO NO METADRIVE (5 EPISODIOS x 500 STEPS)
# ======================================================================================
# Integra todos os pilares tecnicos da disciplina DR4 em malha fechada:
#   1. YOLOv8n (TP2 Q4): deteccao de veiculos e pedestres na camera frontal com estimativa
#      de distancia pinhole no corredor frontal.
#   2. Detector de Faixas BEV (TP1 Q3): homografia Bird's Eye View + HLS + Sobel X + Hough
#      para calculo de desvio lateral em metros e curvatura por frame.
#   3. Maquina de Estados Finitos (AT Ex 1A): estados SEGUIR_FAIXA, ULTRAPASSAR e FREAR
#      comandados pelas deteccoes YOLO, distancia frontal e desvio de faixa.
#   4. Planejamento Spline C1 + Controlador PID (TP3 Q4A/Q4B): atuacao suave em malha
#      fechada por 5 episodios x 500 steps com gravacao de video completo do Episodio 1.
# ======================================================================================


ESTADO_SEGUIR = "SEGUIR_FAIXA"
ESTADO_ULTRAPASSAR = "ULTRAPASSAR"
ESTADO_FREAR = "FREAR"


# Calcula distancia longitudinal e lateral relativa ao veiculo mais proximo na mesma faixa
def consultar_obstaculo_corredor(env):
    ego = env.agent
    pos_ego = np.asarray(ego.position[:2], dtype=float)
    th = float(ego.heading_theta)
    frente = np.array([np.cos(th), np.sin(th)], dtype=float)
    esquerda = np.array([-frente[1], frente[0]], dtype=float)

    dist_min = float("inf")
    lado_esq_livre = True
    lado_dir_livre = True
    for outro in env.engine.traffic_manager.vehicles:
        if outro is ego:
            continue
        rel = np.asarray(outro.position[:2], dtype=float) - pos_ego
        df = float(np.dot(rel, frente))
        dl = float(np.dot(rel, esquerda))
        if 0.0 < df < dist_min and abs(dl) < 2.2:
            dist_min = df
        if -12.0 < df < 24.0:
            if 2.0 <= dl <= 5.5:
                lado_esq_livre = False
            elif -5.5 <= dl <= -2.0:
                lado_dir_livre = False
    return dist_min, lado_esq_livre, lado_dir_livre


# Maquina de estados do agente integrado MetaDrive (SEGUIR_FAIXA, ULTRAPASSAR, FREAR)
class FSMMetaDrive:
    def __init__(self):
        self.estado = ESTADO_SEGUIR
        self.cooldown_ultrap = 0
        self.desloc_ultrap_m = 0.0
        self.passos_frear = 0

    def reset(self):
        self.estado = ESTADO_SEGUIR
        self.cooldown_ultrap = 0
        self.desloc_ultrap_m = 0.0
        self.passos_frear = 0

    def atualizar(self, yolo_res, dist_sim_m, lado_esq_livre, lado_dir_livre, planejador, offset_atual_m, vel_mps):
        if self.cooldown_ultrap > 0:
            self.cooldown_ultrap -= 1

        dist_eff = min(float(yolo_res["distancia_est_m"]), float(dist_sim_m))
        risco_emerg = (dist_eff < 14.5) or (yolo_res["risco_frontal"] and dist_eff < 17.5 and vel_mps > 8.0)
        obstaculo_lento = (yolo_res["risco_frontal"] or dist_sim_m < 28.0) and (dist_eff >= 14.5)

        if risco_emerg:
            self.estado = ESTADO_FREAR
            self.passos_frear += 1
            planejador.reset()
        elif self.estado == ESTADO_FREAR:
            if dist_eff > 19.0:
                self.estado = ESTADO_SEGUIR
                self.passos_frear = 0
        elif self.estado == ESTADO_ULTRAPASSAR:
            if not planejador.ativo:
                self.estado = ESTADO_SEGUIR
                self.cooldown_ultrap = 45
        else:
            if obstaculo_lento and self.cooldown_ultrap == 0 and (lado_esq_livre or lado_dir_livre):
                # Inicia desvio suave por spline cubica dentro do corredor livre
                desloc = -1.6 if lado_esq_livre else 1.6
                planejador.iniciar(offset_atual_m, deslocamento_m=desloc, comprimento_m=36.0)
                self.estado = ESTADO_ULTRAPASSAR

        return self.estado, dist_eff


# Monta quadro split-screen (Camera anotada + HUD a esquerda | Visao Top-Down a direita) para video MP4
def compor_frame_video(cam_bgr, td_bgr, estado, step, vel_mps, desvio_m, fps_inst, n_det):
    cam_r = cv2.resize(cam_bgr, (560, 320), interpolation=cv2.INTER_AREA)
    td_r = cv2.resize(td_bgr, (320, 320), interpolation=cv2.INTER_AREA)

    cor_est = {
        ESTADO_SEGUIR: (46, 160, 67),
        ESTADO_ULTRAPASSAR: (0, 180, 230),
        ESTADO_FREAR: (45, 65, 225),
    }.get(estado, (180, 180, 180))

    # Barra HUD superior legivel sobre a camera
    cv2.rectangle(cam_r, (0, 0), (560, 36), (18, 24, 34), -1)
    cv2.rectangle(cam_r, (6, 6), (154, 30), cor_est, -1)
    cv2.putText(cam_r, estado, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    hud = f"Step {step:03d} | v={vel_mps:4.1f}m/s | d={desvio_m:+.2f}m | YOLO={n_det} | {fps_inst:4.1f}FPS"
    cv2.putText(cam_r, hud, (164, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 242, 250), 1, cv2.LINE_AA)

    cv2.rectangle(td_r, (0, 0), (320, 36), (18, 24, 34), -1)
    cv2.putText(td_r, "Visao Top-Down (Rota + Trafego)", (16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    return np.hstack([cam_r, td_r])


# Plota painel resumo dos 5 episodios (FPS, distancia, permanencia na faixa e distribuicao FSM)
def plotar_metricas_5eps(df_eps, caminho_saida):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6))
    eps_lbl = [f"Ep {int(e)}\n(s={int(s)})" for e, s in zip(df_eps["episodio"], df_eps["seed"])]

    axes[0, 0].bar(eps_lbl, df_eps["fps_medio"], color="#1D6FA5", edgecolor="#222")
    axes[0, 0].axhline(float(df_eps["fps_medio"].mean()), color="#E76F51", linestyle="--", label=f"Media={df_eps['fps_medio'].mean():.1f} FPS")
    axes[0, 0].set_title("FPS Medio do Pipeline Integrado")
    axes[0, 0].set_ylabel("FPS")
    axes[0, 0].grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=8.5)

    axes[0, 1].bar(eps_lbl, df_eps["distancia_m"], color="#2A9D8F", edgecolor="#222")
    axes[0, 1].axhline(float(df_eps["distancia_m"].mean()), color="#1D3557", linestyle="--", label=f"Media={df_eps['distancia_m'].mean():.1f} m")
    axes[0, 1].set_title("Distancia Percorrida (500 steps)")
    axes[0, 1].set_ylabel("Distancia (m)")
    axes[0, 1].grid(axis="y", alpha=0.25)
    axes[0, 1].legend(fontsize=8.5)

    axes[1, 0].bar(eps_lbl, df_eps["pct_dentro_faixa"], color="#E9C46A", edgecolor="#222")
    axes[1, 0].set_ylim(0, 108)
    axes[1, 0].axhline(float(df_eps["pct_dentro_faixa"].mean()), color="#B03A2E", linestyle="--", label=f"Media={df_eps['pct_dentro_faixa'].mean():.1f}%")
    axes[1, 0].set_title("Permanencia Dentro da Faixa (%)")
    axes[1, 0].set_ylabel("Tempo na Faixa (%)")
    axes[1, 0].grid(axis="y", alpha=0.25)
    axes[1, 0].legend(fontsize=8.5)

    x = np.arange(len(eps_lbl))
    axes[1, 1].bar(x, df_eps["pct_seguir_faixa"], color="#2A9D8F", label="SEGUIR_FAIXA")
    axes[1, 1].bar(x, df_eps["pct_ultrapassar"], bottom=df_eps["pct_seguir_faixa"], color="#E9C46A", label="ULTRAPASSAR")
    axes[1, 1].bar(
        x,
        df_eps["pct_frear"],
        bottom=df_eps["pct_seguir_faixa"] + df_eps["pct_ultrapassar"],
        color="#E76F51",
        label="FREAR",
    )
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(eps_lbl)
    axes[1, 1].set_title("Distribuicao dos Estados da FSM (%)")
    axes[1, 1].set_ylabel("Percentual dos Steps (%)")
    axes[1, 1].set_ylim(0, 108)
    axes[1, 1].grid(axis="y", alpha=0.25)
    axes[1, 1].legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    if args.auto:
        matplotlib.use("Agg")

    print(f"=== AT - Exercicio 4A: Agente Final Integrado no MetaDrive ({args.episodes} eps x {args.steps} steps) ===")
    detector_faixas = DetectorFaixasBEV(largura_faixa_m=3.5, comprimento_bev_m=30.0)
    detector_yolo = DetectorTrafegoYOLO(imgsz=416, conf=0.22)

    caminho_video = BASE_DIR / "at-4a_agente_episodio.mp4"
    writer_video = cv2.VideoWriter(
        str(caminho_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        15.0,
        (880, 320),
    )

    linhas_eps = []
    pares_deteccoes = []
    pares_topdown = []
    capturados_estados = set()

    try:
        for idx_ep in range(int(args.episodes)):
            seed = 201 + idx_ep
            env = criar_ambiente_metadrive(
                mapa=4,
                render=False,
                horizonte=args.steps + 120,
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

                fsm = FSMMetaDrive()
                planejador = PlanejadorSplineMudancaFaixa(comprimento_m=36.0)
                controlador = ControladorPIDMetaDrive(vel_alvo_mps=10.5, kp_lat=0.28, ki_lat=0.002, kd_lat=0.09)

                dist_total = 0.0
                colisoes = 0
                em_col_ant = False
                passos_na_faixa = 0
                tempos_step_s = []
                cont_estados = {ESTADO_SEGUIR: 0, ESTADO_ULTRAPASSAR: 0, ESTADO_FREAR: 0}
                total_det_yolo = 0
                desvios_bev = []
                velocidades = []
                steps_exec = 0

                for step in range(int(args.steps)):
                    t0 = time.perf_counter()
                    frame_bgr = extrair_frame_bgr(obs)
                    vel_real = float(getattr(env.agent, "speed", 0.0))
                    velocidades.append(vel_real)

                    # 1) Percepcao: Faixas BEV (desvio em m) + YOLOv8n (veiculos e pedestres)
                    res_faixas = detector_faixas.detectar(frame_bgr)
                    res_yolo = detector_yolo.detectar(frame_bgr, frame_vis=res_faixas["overlay_bgr"])
                    total_det_yolo += int(res_yolo["contagem"])
                    if res_faixas["valido"]:
                        desvios_bev.append(abs(res_faixas["desvio_m"]))

                    # 2) Geometria da pista e verificacao de corredor para FSM
                    faixa_atual = env.agent.lane
                    s_ego, lat_geo_m = faixa_atual.local_coordinates(env.agent.position)
                    erro_heading = normalizar_angulo(
                        float(env.agent.heading_theta) - float(faixa_atual.heading_theta_at(s_ego))
                    )
                    desvio_vis_clip = float(np.clip(res_faixas["desvio_m"], -1.2, 1.2))
                    offset_medido_m = (
                        0.30 * desvio_vis_clip + 0.70 * float(lat_geo_m) if res_faixas["valido"] else float(lat_geo_m)
                    )

                    dist_sim_m, esq_livre, dir_livre = consultar_obstaculo_corredor(env)
                    estado, dist_eff = fsm.atualizar(
                        res_yolo, dist_sim_m, esq_livre, dir_livre, planejador, offset_medido_m, vel_real
                    )
                    cont_estados[estado] += 1

                    # 3) Planejamento + Execucao PID
                    if estado == ESTADO_ULTRAPASSAR and planejador.ativo:
                        ref_lat_m = planejador.avancar(vel_real * dt)
                        vel_alvo = 9.0
                    elif estado == ESTADO_FREAR:
                        ref_lat_m = 0.0
                        vel_alvo = 0.0
                    else:
                        ref_lat_m = 0.0
                        vel_alvo = 10.5 if abs(erro_heading) < 0.14 else 7.8

                    erro_ctrl_m = offset_medido_m - ref_lat_m
                    steer, throttle = controlador.calcular(erro_ctrl_m, erro_heading, vel_real, vel_alvo, dt)
                    if estado == ESTADO_FREAR:
                        throttle = -1.0

                    pos_ant = np.asarray(env.agent.position[:2], dtype=float).copy()
                    obs, _, terminated, truncated, info = env.step(np.asarray([steer, throttle], dtype=np.float32))
                    pos_dep = np.asarray(env.agent.position[:2], dtype=float).copy()
                    dist_total += float(np.linalg.norm(pos_dep - pos_ant))

                    t_step = time.perf_counter() - t0
                    tempos_step_s.append(t_step)
                    fps_inst = 1.0 / max(t_step, 1e-4)

                    col_atual = verificar_colisao_metadrive(info, env.agent)
                    if col_atual and not em_col_ant:
                        colisoes += 1
                    em_col_ant = col_atual

                    fora_pista = bool(info.get("out_of_road", getattr(env.agent, "out_of_road", False)))
                    if (not fora_pista) and abs(float(lat_geo_m)) <= 2.1:
                        passos_na_faixa += 1
                    steps_exec += 1

                    # Gravacao de video completo do Episodio 1 (500 steps -> ~33 s a 15 FPS)
                    if idx_ep == 0:
                        td_bgr = capturar_layout_topdown(env, tamanho=(320, 320), scaling=2.0)
                        quadro_bgr = compor_frame_video(
                            res_yolo["overlay_bgr"],
                            td_bgr,
                            estado,
                            step,
                            vel_real,
                            res_faixas["desvio_m"],
                            fps_inst,
                            res_yolo["contagem"],
                        )
                        writer_video.write(quadro_bgr)

                    # Coleta frames representativos da camera com deteccoes para o painel do relatorio
                    if len(pares_deteccoes) < 6 and (
                        (estado not in capturados_estados and step >= 15)
                        or (idx_ep == 0 and step in (60, 180, 320, 440) and res_yolo["contagem"] > 0)
                    ):
                        capturados_estados.add(estado)
                        pares_deteccoes.append(
                            (
                                f"Ep{idx_ep+1} s{step} | {estado} | YOLO={res_yolo['contagem']} | d={res_faixas['desvio_m']:+.2f}m",
                                res_yolo["overlay_bgr"].copy(),
                            )
                        )

                    if step == args.steps - 1 and idx_ep < 3:
                        td_final = capturar_layout_topdown(env, tamanho=(520, 520), scaling=1.9)
                        pares_topdown.append((f"Rota Top-Down Ep {idx_ep+1} (Seed {seed} | {dist_total:.0f}m)", td_final))

                    if terminated or truncated:
                        break

                fps_med = float(1.0 / max(np.mean(tempos_step_s), 1e-6))
                pct_faixa = 100.0 * passos_na_faixa / max(1, steps_exec)
                linhas_eps.append(
                    {
                        "episodio": idx_ep + 1,
                        "seed": seed,
                        "steps": steps_exec,
                        "fps_medio": round(fps_med, 2),
                        "colisoes": int(colisoes),
                        "taxa_colisao_ep": 1.0 if colisoes > 0 else 0.0,
                        "distancia_m": round(dist_total, 2),
                        "pct_dentro_faixa": round(pct_faixa, 2),
                        "vel_media_mps": round(float(np.mean(velocidades)), 2),
                        "desvio_bev_medio_m": round(float(np.mean(desvios_bev)) if desvios_bev else 0.0, 3),
                        "deteccoes_yolo_total": int(total_det_yolo),
                        "pct_seguir_faixa": round(100.0 * cont_estados[ESTADO_SEGUIR] / max(1, steps_exec), 1),
                        "pct_ultrapassar": round(100.0 * cont_estados[ESTADO_ULTRAPASSAR] / max(1, steps_exec), 1),
                        "pct_frear": round(100.0 * cont_estados[ESTADO_FREAR] / max(1, steps_exec), 1),
                    }
                )
            finally:
                env.close()
    finally:
        writer_video.release()

    df_eps = pd.DataFrame(linhas_eps)
    caminho_csv = BASE_DIR / "at-4a_metricas_5eps.csv"
    caminho_painel = BASE_DIR / "at-4a_painel_deteccoes.png"
    caminho_td = BASE_DIR / "at-4a_topdown.png"
    caminho_graf = BASE_DIR / "at-4a_metricas_5eps.png"

    df_eps.to_csv(caminho_csv, index=False)
    plotar_metricas_5eps(df_eps, caminho_graf)
    if pares_deteccoes:
        criar_painel_opencv(pares_deteccoes[:6], caminho_painel, largura=460, altura=265, colunas=3)
    if pares_topdown:
        criar_painel_opencv(pares_topdown[:3], caminho_td, largura=460, altura=460, colunas=3)

    print("\nEp | Seed | Steps | FPS Medio | Colisoes | Dist (m) | Na Faixa (%) | YOLO Det. | Seguir/Ultra/Frear (%)")
    print("--------------------------------------------------------------------------------------------------------")
    for _, r in df_eps.iterrows():
        print(
            f"{int(r['episodio']):>2} | {int(r['seed']):>4} | {int(r['steps']):>5} | {r['fps_medio']:>9.2f} | "
            f"{int(r['colisoes']):>8} | {r['distancia_m']:>8.2f} | {r['pct_dentro_faixa']:>12.2f} | "
            f"{int(r['deteccoes_yolo_total']):>9} | "
            f"{r['pct_seguir_faixa']:>5.1f}/{r['pct_ultrapassar']:>4.1f}/{r['pct_frear']:>4.1f}"
        )

    tam_video_mb = caminho_video.stat().st_size / (1024.0 * 1024.0)
    fps_global = float(df_eps["fps_medio"].mean())
    taxa_col_global = 100.0 * float(df_eps["taxa_colisao_ep"].mean())
    dist_media = float(df_eps["distancia_m"].mean())
    pct_faixa_media = float(df_eps["pct_dentro_faixa"].mean())

    print(
        f"\nResumo 5 episodios : FPS medio={fps_global:.2f} | Taxa colisao={taxa_col_global:.1f}% "
        f"(total={int(df_eps['colisoes'].sum())}) | Dist. media={dist_media:.2f} m | Na faixa={pct_faixa_media:.2f}%"
    )
    print(f"Video gravado      : {caminho_video.name} ({tam_video_mb:.2f} MB, 1 episodio completo = {args.steps} steps)")

    registrar_metricas_json(
        "ex4a",
        {
            "episodios": int(len(df_eps)),
            "steps_por_episodio": int(args.steps),
            "fps_medio": round(fps_global, 2),
            "taxa_colisao_pct": round(taxa_col_global, 2),
            "total_colisoes": int(df_eps["colisoes"].sum()),
            "distancia_media_m": round(dist_media, 2),
            "pct_dentro_faixa_media": round(pct_faixa_media, 2),
            "total_deteccoes_yolo": int(df_eps["deteccoes_yolo_total"].sum()),
            "desvio_bev_medio_m": round(float(df_eps["desvio_bev_medio_m"].mean()), 3),
            "video_mb": round(tam_video_mb, 2),
        },
    )
    print(
        f"Arquivos salvos: {caminho_csv.name}, {caminho_video.name}, "
        f"{caminho_painel.name}, {caminho_td.name}, {caminho_graf.name}"
    )


if __name__ == "__main__":
    main()
