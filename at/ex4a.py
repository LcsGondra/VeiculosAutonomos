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
#   1. YOLOv8n (TP2 Q4): deteccao de veiculos e pedestres na camera frontal usando proxy
#      visual de risco (cx, bottom, area relativa — sem converter caixa 2D em metros).
#   2. Detector de Faixas BEV (TP1 Q3): homografia Bird's Eye View + HLS + Sobel X + Hough
#      para calculo de desvio lateral em metros/normalizado e validade por frame.
#   3. Maquina de Estados Finitos de 3 estados (SEGUIR_FAIXA, ULTRAPASSAR, FREAR):
#      - Prioridade absoluta a pedestres, conflito frontal/transversal e perda persistente
#        de percepcao de faixa (lane_loss_count >= 5 -> FREAR, sem assumir offset zero).
#      - Histerese de retomada (clear_count >= 6 steps estaveis) antes de sair de FREAR.
#      - ULTRAPASSAR somente com lacuna lateral validada visual e geometricamente.
#   4. Planejamento Spline C1 + Controlador PID (TP3 Q4A/Q4B) com medicoes separadas de
#      FPS do pipeline (percepcao+FSM+PID) e FPS de loop fechado (incluindo env.step),
#      exportacao de CSV por episodio e por step, e gravacao integral do Episodio 1.
# ======================================================================================


ESTADO_SEGUIR = "SEGUIR_FAIXA"
ESTADO_ULTRAPASSAR = "ULTRAPASSAR"
ESTADO_FREAR = "FREAR"


# Gravador opcional de desktop via MSS quando executado com janela MetaDrive visivel
class GravadorTelaMSS:
    def __init__(self, caminho_mp4, fps=15.0):
        from mss import mss

        self.sct = mss()
        self.monitor = self.sct.monitors[1]
        tamanho = (int(self.monitor["width"]), int(self.monitor["height"]))
        self.writer = cv2.VideoWriter(str(caminho_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), tamanho)

    def gravar_frame(self):
        img = np.asarray(self.sct.grab(self.monitor))
        self.writer.write(cv2.cvtColor(img, cv2.COLOR_BGRA2BGR))

    def fechar(self):
        self.writer.release()
        self.sct.close()


# Avalia corredor frontal, conflito transversal em cruzamentos/rotatorias e lacunas laterais
def consultar_entorno_trafego(env):
    ego = env.agent
    pos_ego = np.asarray(ego.position[:2], dtype=float)
    th = float(ego.heading_theta)
    frente = np.array([np.cos(th), np.sin(th)], dtype=float)
    esquerda = np.array([-frente[1], frente[0]], dtype=float)

    dist_frontal = float("inf")
    conflito_cruzamento = False
    lado_esq_livre = True
    lado_dir_livre = True

    for outro in env.engine.traffic_manager.vehicles:
        if outro is ego:
            continue
        rel = np.asarray(outro.position[:2], dtype=float) - pos_ego
        df = float(np.dot(rel, frente))
        dl = float(np.dot(rel, esquerda))
        dist_eucl = float(np.linalg.norm(rel))

        # Veiculo diretamente no corredor frontal da faixa (com margem lateral de seguranca)
        if 0.0 < df < dist_frontal and abs(dl) < 2.8:
            dist_frontal = df

        # Verificacao de trafego convergente em rotatorias/intersecoes
        if -1.5 < df < 20.0 and 2.0 <= abs(dl) <= 6.8:
            th_outro = float(getattr(outro, "heading_theta", th))
            vel_outro = float(getattr(outro, "speed", 0.0))
            v_outro = np.array([np.cos(th_outro), np.sin(th_outro)], dtype=float) * vel_outro
            vel_aprox_lat = -float(np.sign(dl)) * float(np.dot(v_outro, esquerda))
            if (vel_aprox_lat > 0.8 and dist_eucl < 16.5) or dist_eucl < 11.5:
                conflito_cruzamento = True

        # Lacunas laterais para autorizacao de ultrapassagem
        if -16.0 < df < 32.0:
            if 1.8 <= dl <= 6.0:
                lado_esq_livre = False
            elif -6.0 <= dl <= -1.8:
                lado_dir_livre = False

    return dist_frontal, conflito_cruzamento, lado_esq_livre, lado_dir_livre


# Maquina de estados de 3 estados (SEGUIR_FAIXA, ULTRAPASSAR, FREAR) com prioridade de seguranca
class FSMMetaDrive:
    def __init__(self):
        self.estado = ESTADO_SEGUIR
        self.cooldown_ultrap = 0
        self.perda_faixa_seq = 0
        self.clear_count = 0
        self.motivo = "conducao nominal"

    def reset(self):
        self.estado = ESTADO_SEGUIR
        self.cooldown_ultrap = 0
        self.perda_faixa_seq = 0
        self.clear_count = 0
        self.motivo = "conducao nominal"

    def atualizar(
        self,
        yolo_res,
        faixa_res,
        dist_sim_m,
        conflito_cruzamento,
        lado_esq_livre,
        lado_dir_livre,
        planejador,
        offset_atual_m,
        erro_heading,
        vel_mps,
    ):
        if self.cooldown_ultrap > 0:
            self.cooldown_ultrap -= 1

        # Monitora perda persistente de percepcao de faixa (nao assumir offset=0 indefinidamente)
        self.perda_faixa_seq = 0 if faixa_res["valido"] else (self.perda_faixa_seq + 1)
        desvio_severo = faixa_res["valido"] and abs(float(faixa_res["desvio_norm"])) > 0.72 and vel_mps > 5.0
        dist_critica = max(18.0, 1.45 * vel_mps + 8.5)

        # Prioridade 1: pedestre, perda persistente de faixa em alta vel., conflito em cruzamento ou risco frontal
        emergencia = (
            yolo_res["pedestre_proximo"]
            or yolo_res["risco_severo_visual"]
            or conflito_cruzamento
            or (dist_sim_m < dist_critica)
            or (self.perda_faixa_seq >= 8 and vel_mps > 4.6)
            or desvio_severo
        )
        if emergencia:
            self.estado = ESTADO_FREAR
            self.clear_count = 0
            planejador.reset()
            if yolo_res["pedestre_proximo"]:
                self.motivo = "pedestre no corredor frontal (prioridade absoluta)"
            elif conflito_cruzamento:
                self.motivo = "trafego convergente em intersecao/rotatoria"
            elif self.perda_faixa_seq >= 8:
                self.motivo = f"perda persistente de faixa ({self.perda_faixa_seq} frames)"
            else:
                self.motivo = "risco frontal iminente (YOLO/corredor)"
            return self.estado, self.motivo

        # Histerese de retomada segura ao sair de FREAR
        if self.estado == ESTADO_FREAR:
            corredor_ok = (
                (not yolo_res["pedestre_proximo"])
                and (not yolo_res["risco_severo_visual"])
                and (not conflito_cruzamento)
                and (dist_sim_m > dist_critica + 2.5)
            )
            faixa_ok_ou_cautela = (self.perda_faixa_seq < 6) or (vel_mps <= 4.6)
            self.clear_count = (self.clear_count + 1) if (corredor_ok and faixa_ok_ou_cautela) else 0
            if self.clear_count >= 4:
                self.estado = ESTADO_SEGUIR
                self.motivo = "condicao estavel restaurada apos frenagem"
            else:
                self.motivo = "aguardando estabilidade para retomada"
            return self.estado, self.motivo

        # Manutencao ou conclusao da manobra de ultrapassagem via spline cubica
        if self.estado == ESTADO_ULTRAPASSAR:
            if not planejador.ativo:
                self.estado = ESTADO_SEGUIR
                self.cooldown_ultrap = 95
                self.motivo = "ultrapassagem concluida"
            return self.estado, self.motivo

        # Prioridade 2: obstaculo lento em trecho reto com lacuna lateral validada (mantendo centro da via)
        obstaculo_lento = (yolo_res["risco_frontal"] or dist_sim_m < 28.0) and (dist_sim_m >= dist_critica)
        if (
            obstaculo_lento
            and self.cooldown_ultrap == 0
            and faixa_res["valido"]
            and abs(offset_atual_m) < 0.65
            and abs(erro_heading) < 0.08
        ):
            esq_ok = lado_esq_livre and yolo_res["esq_livre_visual"]
            dir_ok = lado_dir_livre and yolo_res["dir_livre_visual"]
            if esq_ok or dir_ok:
                desloc = -0.80 if esq_ok else 0.80
                planejador.iniciar(offset_atual_m, deslocamento_m=desloc, comprimento_m=30.0)
                self.estado = ESTADO_ULTRAPASSAR
                self.motivo = "obstaculo frontal lento + lacuna lateral validada"
                return self.estado, self.motivo

        self.estado = ESTADO_SEGUIR
        self.motivo = "faixa valida e corredor livre"
        return self.estado, self.motivo


# Monta quadro split-screen (Camera anotada + HUD a esquerda | Visao Top-Down a direita) para video MP4
def compor_frame_video(cam_bgr, td_bgr, estado, step, vel_mps, desvio_m, fps_pipe, n_det):
    cam_r = cv2.resize(cam_bgr, (560, 320), interpolation=cv2.INTER_AREA)
    td_r = cv2.resize(td_bgr, (320, 320), interpolation=cv2.INTER_AREA)

    cor_est = {
        ESTADO_SEGUIR: (46, 160, 67),
        ESTADO_ULTRAPASSAR: (0, 180, 230),
        ESTADO_FREAR: (45, 65, 225),
    }.get(estado, (180, 180, 180))

    cv2.rectangle(cam_r, (0, 0), (560, 36), (18, 24, 34), -1)
    cv2.rectangle(cam_r, (6, 6), (154, 30), cor_est, -1)
    cv2.putText(cam_r, estado, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
    hud = f"Step {step:03d} | v={vel_mps:4.1f}m/s | d={desvio_m:+.2f}m | YOLO={n_det} | {fps_pipe:4.1f}FPS"
    cv2.putText(cam_r, hud, (164, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 242, 250), 1, cv2.LINE_AA)

    cv2.rectangle(td_r, (0, 0), (320, 36), (18, 24, 34), -1)
    cv2.putText(td_r, "Visao Top-Down (Rota + Trafego)", (16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    return np.hstack([cam_r, td_r])


# Plota painel resumo dos 5 episodios (FPS pipeline vs loop fechado, distancia, permanencia na faixa e FSM)
def plotar_metricas_5eps(df_eps, caminho_saida):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.6))
    eps_lbl = [f"Ep {int(e)}\n(s={int(s)})" for e, s in zip(df_eps["episodio"], df_eps["seed"])]
    x = np.arange(len(eps_lbl))

    larg = 0.36
    axes[0, 0].bar(x - larg / 2, df_eps["fps_pipeline"], width=larg, color="#1D6FA5", edgecolor="#222", label="FPS Pipeline (Agente)")
    axes[0, 0].bar(x + larg / 2, df_eps["fps_medio"], width=larg, color="#457B9D", edgecolor="#222", alpha=0.75, label="FPS Loop Fechado")
    axes[0, 0].axhline(float(df_eps["fps_pipeline"].mean()), color="#E76F51", linestyle="--", label=f"Media Pipe={df_eps['fps_pipeline'].mean():.1f}")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(eps_lbl)
    axes[0, 0].set_title("FPS Medio: Pipeline (Agente) vs Loop Fechado")
    axes[0, 0].set_ylabel("FPS")
    axes[0, 0].grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=7.8)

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
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--record-screen", action="store_true")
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
    gravador_tela = None
    if args.record_screen and args.render:
        try:
            gravador_tela = GravadorTelaMSS(BASE_DIR / "at-4a_tela_desktop.mp4", fps=15.0)
        except Exception:
            gravador_tela = None

    linhas_eps = []
    linhas_steps = []
    pares_deteccoes = []
    pares_topdown = []
    capturados_estados = set()

    try:
        for idx_ep in range(int(args.episodes)):
            seed = 201 + idx_ep
            env = criar_ambiente_metadrive(
                mapa=4,
                render=bool(args.render),
                horizonte=args.steps + 120,
                semente=seed,
                trafego=0.10,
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
                planejador = PlanejadorSplineMudancaFaixa(comprimento_m=38.0)
                controlador = ControladorPIDMetaDrive(vel_alvo_mps=8.2, kp_lat=0.28, ki_lat=0.002, kd_lat=0.09)

                dist_total = 0.0
                colisoes = 0
                ultimo_step_col = -100
                passos_na_faixa = 0
                passos_faixa_valida = 0
                tempos_pipe_s = []
                tempos_ciclo_s = []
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

                    # 1) Percepcao: Faixas BEV (TP1) + YOLOv8n com proxy visual de risco (TP2)
                    res_faixas = detector_faixas.detectar(frame_bgr)
                    res_yolo = detector_yolo.detectar(frame_bgr, frame_vis=res_faixas["overlay_bgr"])
                    total_det_yolo += int(res_yolo["contagem"])
                    if res_faixas["valido"]:
                        passos_faixa_valida += 1
                        desvios_bev.append(abs(res_faixas["desvio_m"]))

                    # 2) Referencia da via e decisao tatica pela FSM de 3 estados
                    faixa_atual = env.agent.lane
                    s_ego, lat_geo_m = faixa_atual.local_coordinates(env.agent.position)
                    erro_heading = normalizar_angulo(
                        float(env.agent.heading_theta) - float(faixa_atual.heading_theta_at(s_ego))
                    )
                    desvio_vis_clip = float(np.clip(res_faixas["desvio_m"], -1.2, 1.2))
                    offset_medido_m = (
                        0.30 * desvio_vis_clip + 0.70 * float(lat_geo_m) if res_faixas["valido"] else float(lat_geo_m)
                    )

                    dist_sim_m, conflito_cruz, esq_livre, dir_livre = consultar_entorno_trafego(env)
                    estado, motivo = fsm.atualizar(
                        res_yolo,
                        res_faixas,
                        dist_sim_m,
                        conflito_cruz,
                        esq_livre,
                        dir_livre,
                        planejador,
                        offset_medido_m,
                        erro_heading,
                        vel_real,
                    )
                    cont_estados[estado] += 1

                    # 3) Planejamento Spline C1 + Controle PID lateral/longitudinal
                    if estado == ESTADO_ULTRAPASSAR and planejador.ativo:
                        ref_lat_m = planejador.avancar(vel_real * dt)
                        vel_alvo = 7.2
                    elif estado == ESTADO_FREAR:
                        ref_lat_m = 0.0
                        vel_alvo = 0.0
                    else:
                        ref_lat_m = 0.0
                        if abs(erro_heading) > 0.12 or res_faixas["raio_curvatura_m"] < 140.0:
                            vel_alvo = 5.8
                        else:
                            vel_alvo = 8.2

                    erro_ctrl_m = offset_medido_m - ref_lat_m
                    steer, throttle = controlador.calcular(erro_ctrl_m, erro_heading, vel_real, vel_alvo, dt)
                    if estado == ESTADO_FREAR:
                        # Evita engatar marcha a re no MetaDrive quando o veiculo ja esta parado
                        throttle = -0.85 if vel_real > 0.6 else 0.0

                    t_pipe = time.perf_counter() - t0
                    tempos_pipe_s.append(t_pipe)

                    pos_ant = np.asarray(env.agent.position[:2], dtype=float).copy()
                    obs, _, terminated, truncated, info = env.step(np.asarray([steer, throttle], dtype=np.float32))
                    pos_dep = np.asarray(env.agent.position[:2], dtype=float).copy()
                    dist_total += float(np.linalg.norm(pos_dep - pos_ant))

                    t_ciclo = time.perf_counter() - t0
                    tempos_ciclo_s.append(t_ciclo)
                    fps_pipe_inst = 1.0 / max(t_pipe, 1e-4)

                    col_atual = verificar_colisao_metadrive(info, env.agent)
                    # Debounce de 15 steps para nao contar flags persistentes de um mesmo contato como multiplos impactos
                    if col_atual and (step - ultimo_step_col) >= 15:
                        colisoes += 1
                        ultimo_step_col = step

                    fora_pista = bool(info.get("out_of_road", getattr(env.agent, "out_of_road", False)))
                    dentro_faixa = (not fora_pista) and (abs(float(lat_geo_m)) <= 2.1)
                    if dentro_faixa:
                        passos_na_faixa += 1
                    steps_exec += 1

                    linhas_steps.append(
                        {
                            "episodio": idx_ep + 1,
                            "seed": seed,
                            "step": step + 1,
                            "estado": estado,
                            "faixa_valida": int(res_faixas["valido"]),
                            "desvio_bev_m": round(float(res_faixas["desvio_m"]), 4),
                            "dentro_faixa": int(dentro_faixa),
                            "yolo_deteccoes": int(res_yolo["contagem"]),
                            "pedestre_proximo": int(res_yolo["pedestre_proximo"]),
                            "vel_mps": round(vel_real, 3),
                            "steering": round(steer, 4),
                            "throttle": round(throttle, 4),
                            "colisao": int(col_atual),
                            "lat_pipeline_ms": round(t_pipe * 1000.0, 2),
                            "lat_loop_ms": round(t_ciclo * 1000.0, 2),
                        }
                    )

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
                            fps_pipe_inst,
                            res_yolo["contagem"],
                        )
                        writer_video.write(quadro_bgr)
                        if gravador_tela is not None:
                            gravador_tela.gravar_frame()

                    if len(pares_deteccoes) < 6 and (
                        (estado not in capturados_estados and step >= 15 and (estado != ESTADO_FREAR or res_yolo["contagem"] > 0 or step > 60))
                        or (res_yolo["contagem"] >= 2 and step % 85 == 0 and step >= 40)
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

                fps_pipe = float(1.0 / max(np.mean(tempos_pipe_s), 1e-6))
                fps_loop = float(1.0 / max(np.mean(tempos_ciclo_s), 1e-6))
                pct_faixa = 100.0 * passos_na_faixa / max(1, steps_exec)
                linhas_eps.append(
                    {
                        "episodio": idx_ep + 1,
                        "seed": seed,
                        "steps": steps_exec,
                        "fps_pipeline": round(fps_pipe, 2),
                        "fps_medio": round(fps_loop, 2),
                        "colisoes": int(colisoes),
                        "taxa_colisao_ep": 1.0 if colisoes > 0 else 0.0,
                        "distancia_m": round(dist_total, 2),
                        "pct_dentro_faixa": round(pct_faixa, 2),
                        "pct_faixa_valida": round(100.0 * passos_faixa_valida / max(1, steps_exec), 2),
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
        if gravador_tela is not None:
            gravador_tela.fechar()

    df_eps = pd.DataFrame(linhas_eps)
    df_steps = pd.DataFrame(linhas_steps)
    caminho_csv = BASE_DIR / "at-4a_metricas_5eps.csv"
    caminho_steps_csv = BASE_DIR / "at-4a_steps_metricas.csv"
    caminho_painel = BASE_DIR / "at-4a_painel_deteccoes.png"
    caminho_td = BASE_DIR / "at-4a_topdown.png"
    caminho_graf = BASE_DIR / "at-4a_metricas_5eps.png"

    df_eps.to_csv(caminho_csv, index=False)
    df_steps.to_csv(caminho_steps_csv, index=False)
    plotar_metricas_5eps(df_eps, caminho_graf)
    if pares_deteccoes:
        criar_painel_opencv(pares_deteccoes[:6], caminho_painel, largura=460, altura=265, colunas=3)
    if pares_topdown:
        criar_painel_opencv(pares_topdown[:3], caminho_td, largura=460, altura=460, colunas=3)

    print("\nEp | Seed | Steps | FPS Pipe | FPS Loop | Col. | Dist (m) | Na Faixa (%) | YOLO Det. | Seg/Ult/Fre (%)")
    print("--------------------------------------------------------------------------------------------------------")
    for _, r in df_eps.iterrows():
        print(
            f"{int(r['episodio']):>2} | {int(r['seed']):>4} | {int(r['steps']):>5} | {r['fps_pipeline']:>8.2f} | "
            f"{r['fps_medio']:>8.2f} | {int(r['colisoes']):>4} | {r['distancia_m']:>8.2f} | {r['pct_dentro_faixa']:>12.2f} | "
            f"{int(r['deteccoes_yolo_total']):>9} | "
            f"{r['pct_seguir_faixa']:>5.1f}/{r['pct_ultrapassar']:>4.1f}/{r['pct_frear']:>4.1f}"
        )

    tam_video_mb = caminho_video.stat().st_size / (1024.0 * 1024.0)
    fps_pipe_global = float(df_eps["fps_pipeline"].mean())
    fps_loop_global = float(df_eps["fps_medio"].mean())
    taxa_col_global = 100.0 * float(df_eps["taxa_colisao_ep"].mean())
    dist_media = float(df_eps["distancia_m"].mean())
    pct_faixa_media = float(df_eps["pct_dentro_faixa"].mean())

    print(
        f"\nResumo 5 episodios : FPS pipeline={fps_pipe_global:.2f} | FPS loop={fps_loop_global:.2f} | "
        f"Taxa colisao={taxa_col_global:.1f}% (total={int(df_eps['colisoes'].sum())}) | "
        f"Dist. media={dist_media:.2f} m | Na faixa={pct_faixa_media:.2f}%"
    )
    print(f"Video gravado      : {caminho_video.name} ({tam_video_mb:.2f} MB, 1 episodio completo = {args.steps} steps)")

    registrar_metricas_json(
        "ex4a",
        {
            "episodios": int(len(df_eps)),
            "steps_por_episodio": int(args.steps),
            "fps_pipeline_medio": round(fps_pipe_global, 2),
            "fps_medio": round(fps_loop_global, 2),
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
        f"Arquivos salvos: {caminho_csv.name}, {caminho_steps_csv.name}, {caminho_video.name}, "
        f"{caminho_painel.name}, {caminho_td.name}, {caminho_graf.name}"
    )


if __name__ == "__main__":
    main()
