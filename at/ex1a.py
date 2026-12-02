import argparse
import math
from dataclasses import asdict, dataclass
import cv2
import gymnasium as gym
import highway_env
import matplotlib
import numpy as np
import pandas as pd
from simple_pid import PID
from utils import BASE_DIR, criar_painel_opencv, normalizar_angulo, registrar_metricas_json


# ======================================================================================
# ANALISE TECNICA DOS NIVEIS SAE J3016 (L0-L5) E ENQUADRAMENTO LEGAL / DE SEGURANCA
# ======================================================================================
# Os 5 niveis de automacao (alem do Nivel 0 - Sem Automacao) segundo a norma SAE J3016:
#   - Nivel 0 (Sem Automacao): humano executa integralmente a Tarefa Dinamica de Direcao
#     (DDT: controle lateral e longitudinal + monitoramento de objetos e eventos OEDR).
#   - Nivel 1 (Assistencia ao Condutor): sistema controla OU eixo lateral (LKA) OU eixo
#     longitudinal (ACC) de forma sustentada; humano controla o outro eixo e todo o OEDR.
#   - Nivel 2 (Automacao Parcial): sistema executa simultaneamente controle lateral (LKA)
#     e longitudinal (ACC), mas o condutor humano permanece legalmente responsavel pelo
#     monitoramento continuo do ambiente (OEDR) e intervencao imediata em qualquer falha.
#   - Nivel 3 (Automacao Condicional): dentro de um Dominio de Projeto Operacional (ODD)
#     definido (ex.: rodovia mapeada ate 60-130 km/h), o proprio sistema executa toda a
#     DDT e o OEDR. O humano nao precisa monitorar continuamente, mas deve atuar como
#     usuario pronto para fallback (DDT fallback-ready) quando o sistema emite um pedido
#     de retomada (takeover request) por limite de ODD ou falha.
#   - Nivel 4 (Alta Automacao): dentro do seu ODD, o sistema executa toda a DDT, o OEDR
#     e tambem o fallback autonomo ate uma Condicao de Risco Minimo (MRM - Minimal Risk
#     Condition, ex.: estacionar no acostamento) sem depender de intervencao humana.
#   - Nivel 5 (Automacao Plena): igual ao L4, porem sem restricao de ODD (qualquer via,
#     clima ou condicao operacional onde um humano habilitado conseguiria dirigir).
#
# POR QUE A TRANSICAO L2 -> L3 E CRITICA DO PONTO DE VISTA LEGAL E DE SEGURANCA:
#   1. Inversao da responsabilidade civil e penal: em L2, qualquer colisao recai sobre o
#      condutor humano (que tinha dever legal de supervisao continua). Em L3, enquanto o
#      sistema esta ativo dentro do ODD e sem takeover expirado, a responsabilidade legal
#      transfere-se ao fabricante/operador do sistema automatizado (ex.: UNECE R157 ALKS).
#   2. Risco de "out-of-the-loop" na retomada (handover): em L3 o motorista pode desviar
#      a atencao da via; logo, o sistema precisa garantir janela de transicao segura (tipicamente
#      4 a 10 s), monitoramento de estado do condutor (DMS) e contingencia automatica caso o
#      humano nao responda ao alerta — sob risco de acidente grave em alta velocidade.
#   3. Requisitos de redundancia e validacao (ISO 26262 / ISO 21448 SOTIF): diferenca entre
#      L2, L3 e L4 exige escalonamento severo de redundancia sensorial, computacional e de
#      atuacao (freio/direcao fail-operational em L3/L4 vs fail-safe em L2).
#   4. Enquadramento do sistema implementado neste script:
#      - Modo L2: enquadra-se em SAE L2 (LKA + ACC + frenagem de emergencia AEB reativa,
#        sem iniciativa autonoma de ultrapassagem; requer supervisao continua).
#      - Modo L3: representa um prototipo didatico de comportamento SAE L3 em rodovia
#        (adiciona mudanca de faixa autonoma por velocidade minima com verificacao de
#        lacunas e supervisao de ODD/takeover), embora em producao a certificacao L3 exija
#        redundancia fisica de sensores, DMS e homologacao formal de ODD.
# ======================================================================================


ESTADO_SEGUIR = "SEGUIR_FAIXA"
ESTADO_ULTRAPASSAR = "ULTRAPASSAR"
ESTADO_FREAR = "FREAR_EMERGÊNCIA"
ESTADO_PARADO = "PARADO"


@dataclass
class TransicaoEstado:
    modo: str
    step: int
    tempo_s: float
    anterior: str
    atual: str
    motivo: str


@dataclass
class RegistroStep:
    modo: str
    step: int
    tempo_s: float
    estado: str
    velocidade_mps: float
    distancia_frente_m: float
    velocidade_rel_mps: float
    ttc_s: float
    erro_lateral_m: float
    aceleracao: float
    estercamento: float
    faixa_atual: int
    faixa_alvo: int
    takeover_ativo: bool
    colisao: bool


# Configura highway-v0 em acao continua [aceleracao, estercamento] para controle PID + FSM
def criar_ambiente_highway(render_mode="rgb_array", duracao=140):
    try:
        gym.register_envs(highway_env)
    except Exception:
        pass
    cfg = {
        "action": {
            "type": "ContinuousAction",
            "acceleration_range": [-5.0, 5.0],
            "steering_range": [-math.pi / 6.0, math.pi / 6.0],
            "longitudinal": True,
            "lateral": True,
            "clip": True,
        },
        "observation": {"type": "Kinematics", "vehicles_count": 7},
        "lanes_count": 4,
        "vehicles_count": 0,
        "controlled_vehicles": 1,
        "initial_lane_id": 1,
        "duration": int(duracao),
        "ego_spacing": 2,
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "offroad_terminal": False,
        "show_trajectories": False,
        "screen_width": 840,
        "screen_height": 260,
    }
    return gym.make("highway-v0", config=cfg, render_mode=render_mode)


# Calcula coordenada longitudinal s e erro lateral relativo a uma faixa
def coordenadas_faixa(rede, indice_faixa, posicao):
    faixa = rede.get_lane(indice_faixa)
    s, lat = faixa.local_coordinates(posicao)
    return float(s), float(lat), faixa


# Identifica o veiculo mais proximo a frente na faixa consultada
def veiculo_a_frente(base, ego, indice_faixa):
    s_ego, _, _ = coordenadas_faixa(base.road.network, indice_faixa, ego.position)
    candidatos = []
    for v in base.road.vehicles:
        if v is ego or getattr(v, "lane_index", None) != indice_faixa:
            continue
        s_outro, _, _ = coordenadas_faixa(base.road.network, indice_faixa, v.position)
        gap = s_outro - s_ego
        if gap > 0.0:
            candidatos.append((gap, v))
    if not candidatos:
        return None, float("inf")
    gap, v = min(candidatos, key=lambda item: item[0])
    return v, float(gap)


# Avalia espaco livre a frente/atras e velocidade media nas faixas adjacentes
def metricas_faixa_adjacente(base, ego, indice_faixa):
    s_ego, _, _ = coordenadas_faixa(base.road.network, indice_faixa, ego.position)
    gap_frente, gap_tras = float("inf"), float("inf")
    vel_tras = 0.0
    vels = []
    for v in base.road.vehicles:
        if v is ego or getattr(v, "lane_index", None) != indice_faixa:
            continue
        s_outro, _, _ = coordenadas_faixa(base.road.network, indice_faixa, v.position)
        delta = s_outro - s_ego
        if abs(delta) < 110.0:
            vels.append(float(v.speed))
        if delta > 0.0:
            gap_frente = min(gap_frente, float(delta))
        elif delta < 0.0 and abs(delta) < gap_tras:
            gap_tras = abs(float(delta))
            vel_tras = float(v.speed)
    vel_media = float(np.mean(vels)) if vels else max(float(ego.speed), 26.0)
    return gap_frente, gap_tras, vel_tras, vel_media


# Maquina de Estados Finitos (FSM) combinando PID LKA+ACC (L2) e ultrapassagem/ODD (L3)
class ControladorFSMHighway:
    def __init__(self, env, modo="L3", vel_cruzeiro=25.0, vel_min_l3=18.0):
        self.env = env
        self.base = env.unwrapped
        self.modo = str(modo).upper()
        self.ego = self.base.vehicle
        self.dt = 1.0 / float(self.base.config["policy_frequency"])
        self.vel_cruzeiro = float(vel_cruzeiro)
        self.vel_min_l3 = float(vel_min_l3)
        self.faixa_alvo = self.ego.lane_index
        self.lider_ultrapassado = None
        self.estado = ESTADO_SEGUIR
        self.passos_parado = 0
        self.takeover_ativo = False
        self.transicoes = []
        self.registros = []

        # Controladores PID baseados na sintonia equilibrada do TP3 adaptada para acao continua
        self.pid_lateral = PID(0.08, 0.001, 0.05, setpoint=0.0, sample_time=None, output_limits=(-0.22, 0.22))
        self.pid_acc = PID(0.16, 0.012, 0.02, setpoint=self.vel_cruzeiro, sample_time=None, output_limits=(-1.0, 1.0))

    def _transitar(self, step, novo_estado, motivo):
        if novo_estado == self.estado:
            return
        anterior = self.estado
        self.estado = novo_estado
        self.transicoes.append(
            TransicaoEstado(self.modo, int(step), round(step * self.dt, 2), anterior, novo_estado, motivo)
        )
        print(f"[FSM][{self.modo}] step={step:03d} | {anterior} -> {novo_estado} ({motivo})")

    def _erro_faixa(self, indice_faixa):
        s, lat, faixa = coordenadas_faixa(self.base.road.network, indice_faixa, self.ego.position)
        erro_h = normalizar_angulo(float(self.ego.heading) - float(faixa.heading_at(s)))
        return float(lat), float(erro_h)

    def _buscar_faixa_segura(self):
        origem, destino, id_atual = self.ego.lane_index
        n_faixas = int(self.base.config.get("lanes_count", 4))
        melhores = []
        for cand_id in (int(id_atual) - 1, int(id_atual) + 1):
            if not (0 <= cand_id < n_faixas):
                continue
            idx = (origem, destino, cand_id)
            gap_f, gap_t, vel_t, vel_faixa = metricas_faixa_adjacente(self.base, self.ego, idx)
            req_f = max(24.0, float(self.ego.speed) * 1.25)
            req_t = max(16.0, vel_t * 1.0)
            if gap_f > req_f and gap_t > req_t and vel_faixa > float(self.ego.speed) + 1.0:
                melhores.append((vel_faixa, idx, gap_f, gap_t))
        if not melhores:
            return None
        return max(melhores, key=lambda x: x[0])

    # Calcula acao [aceleracao, estercamento] e atualiza transicoes da FSM no step atual
    def calcular_acao(self, step):
        self.ego = self.base.vehicle
        vel = float(self.ego.speed)
        lider, dist = veiculo_a_frente(self.base, self.ego, self.ego.lane_index)
        vel_lider = float(lider.speed) if lider is not None else vel
        vel_rel = vel - vel_lider
        ttc = dist / vel_rel if (vel_rel > 0.2 and math.isfinite(dist)) else float("inf")

        # Supervisao didatica de ODD no modo L3 (velocidade acima do envelope exige alerta de retomada)
        self.takeover_ativo = self.modo == "L3" and vel > 32.0

        dist_frenagem = (max(0.0, vel_rel) ** 2) / (2.0 * 4.5) + 7.5
        emergencia = (
            (vel_rel > 1.5 and dist < dist_frenagem)
            or (math.isfinite(ttc) and ttc < 1.8 and dist < 34.0)
            or (dist < 11.0 and vel > 1.0)
        )
        if emergencia and self.estado not in (ESTADO_PARADO, ESTADO_FREAR):
            self._transitar(
                step,
                ESTADO_FREAR,
                f"dist={dist:.1f}m, v_rel={vel_rel:.1f}m/s, TTC={ttc:.2f}s",
            )

        if self.estado == ESTADO_FREAR:
            acel = -1.0
            lat, erro_h = self._erro_faixa(self.ego.lane_index)
            steer = float(self.pid_lateral(lat, dt=self.dt)) - 0.30 * erro_h
            if vel < 0.55:
                self._transitar(step, ESTADO_PARADO, "velocidade < 0.55 m/s apos frenagem de emergencia")
                self.passos_parado = 0
            elif (lider is None or dist > 38.0) and vel_rel <= 0.0:
                self._transitar(step, ESTADO_SEGUIR, "risco frontal dissipado antes da parada total")
        elif self.estado == ESTADO_PARADO:
            acel = -1.0
            lat, erro_h = self._erro_faixa(self.ego.lane_index)
            steer = 0.0
            self.passos_parado += 1
            via_livre = (lider is None) or (dist > 30.0 and vel_lider > 4.0)
            if via_livre and self.passos_parado >= int(2.0 / self.dt):
                self._transitar(step, ESTADO_SEGUIR, "corredor frontal liberado apos parada segura")
        else:
            # Controle longitudinal ACC via PID
            gap_desejado = 12.0 + 1.25 * vel
            vel_alvo = self.vel_cruzeiro
            if lider is not None:
                vel_alvo = min(self.vel_cruzeiro, vel_lider + 0.30 * (dist - gap_desejado))
                vel_alvo = max(0.0, vel_alvo)
            self.pid_acc.setpoint = vel_alvo
            acel = float(self.pid_acc(vel, dt=self.dt))

            # Logica L3: mudanca de faixa automatica quando lider lento reduz velocidade abaixo do minimo
            if self.modo == "L3" and self.estado == ESTADO_SEGUIR:
                lider_lento = (
                    lider is not None
                    and vel_lider < self.vel_min_l3
                    and dist < 68.0
                    and vel < self.vel_min_l3 + 3.5
                    and step >= 15
                )
                if lider_lento:
                    cand = self._buscar_faixa_segura()
                    if cand is not None:
                        _, idx_alvo, gf, gt = cand
                        self.faixa_alvo = idx_alvo
                        self.lider_ultrapassado = lider
                        self._transitar(
                            step,
                            ESTADO_ULTRAPASSAR,
                            f"v_lider={vel_lider:.1f}m/s < {self.vel_min_l3:.1f}m/s; faixa {idx_alvo[2]} livre (f={gf:.0f}m)",
                        )

            if self.estado == ESTADO_ULTRAPASSAR:
                lat, erro_h = self._erro_faixa(self.faixa_alvo)
                steer = float(np.clip(float(self.pid_lateral(lat, dt=self.dt)) - 0.55 * erro_h, -0.22, 0.22))
                s_ego, lat_alvo, faixa_obj = coordenadas_faixa(self.base.road.network, self.faixa_alvo, self.ego.position)
                h_alvo = normalizar_angulo(float(self.ego.heading) - float(faixa_obj.heading_at(s_ego)))
                ultrapassou = True
                if self.lider_ultrapassado is not None:
                    s_lid, _, _ = coordenadas_faixa(
                        self.base.road.network, self.faixa_alvo, self.lider_ultrapassado.position
                    )
                    ultrapassou = (s_ego - s_lid) > 12.0
                if abs(lat_alvo) < 0.35 and abs(h_alvo) < math.radians(5.0) and ultrapassou:
                    self.lider_ultrapassado = None
                    self._transitar(step, ESTADO_SEGUIR, f"ultrapassagem concluida na faixa {self.faixa_alvo[2]}")
            else:
                self.faixa_alvo = self.ego.lane_index
                lat, erro_h = self._erro_faixa(self.ego.lane_index)
                steer = float(np.clip(float(self.pid_lateral(lat, dt=self.dt)) - 0.55 * erro_h, -0.22, 0.22))

        acao = np.asarray([np.clip(acel, -1.0, 1.0), np.clip(steer, -1.0, 1.0)], dtype=np.float32)
        reg = RegistroStep(
            modo=self.modo,
            step=int(step),
            tempo_s=round(step * self.dt, 2),
            estado=self.estado,
            velocidade_mps=round(vel, 3),
            distancia_frente_m=round(dist, 3) if math.isfinite(dist) else 999.0,
            velocidade_rel_mps=round(vel_rel, 3),
            ttc_s=round(ttc, 3) if math.isfinite(ttc) else 999.0,
            erro_lateral_m=round(lat, 4),
            aceleracao=round(float(acao[0]), 4),
            estercamento=round(float(acao[1]), 4),
            faixa_atual=int(self.ego.lane_index[2]),
            faixa_alvo=int(self.faixa_alvo[2]),
            takeover_ativo=bool(self.takeover_ativo),
            colisao=bool(getattr(self.ego, "crashed", False)),
        )
        self.registros.append(reg)
        return acao, reg


# Cria trafego controlado na rodovia para exercitar todos os estados da FSM sem colisoes
def configurar_cenario_trafego(env, modo):
    from highway_env.vehicle.kinematics import Vehicle

    base = env.unwrapped
    ego = base.vehicle
    origem, destino, _ = ego.lane_index
    ego.speed = 21.0
    s_ego, _, _ = coordenadas_faixa(base.road.network, ego.lane_index, ego.position)

    veiculos = [ego]
    # Veiculo lento na faixa 1 (gatilho de ACC em L2 e de ultrapassagem em L3)
    lider_lento = Vehicle.make_on_lane(base.road, (origem, destino, 1), longitudinal=s_ego + 62.0, speed=11.0)
    veiculos.append(lider_lento)

    # Veiculos de fundo em outras faixas para trafego realista sem bloquear o trajeto
    for faixa_id, dist_s, vel in [
        (3, 95.0, 26.0),
        (2, 160.0, 26.5),
        (0, 260.0, 26.5),
    ]:
        veiculos.append(
            Vehicle.make_on_lane(base.road, (origem, destino, faixa_id), longitudinal=s_ego + dist_s, speed=vel)
        )

    base.road.vehicles = veiculos
    return {
        "lider_lento": lider_lento,
        "obstaculo_emergencia": None,
        "evento_disparado": False,
        "bloqueio_l3": False,
        "obstaculo_l3": None,
        "liberado": False,
        "liberado_l3": False,
    }


# Atualiza eventos dinamicos na via para testar ultrapassagem, frenagem de emergencia e parada
def atualizar_eventos_trafego(env, cenario, step, controlador):
    from highway_env.vehicle.kinematics import Vehicle

    base = env.unwrapped
    ego = base.vehicle
    origem, destino, id_atual = ego.lane_index
    s_ego, _, _ = coordenadas_faixa(base.road.network, ego.lane_index, ego.position)

    # Evento 1: obstaculo parado em distancia critica (em L2 gera AEB+PARADO; em L3 gera 2a ultrapassagem se faixa livre)
    step_disparo = 140 if controlador.modo == "L2" else 200
    if (not cenario["evento_disparado"]) and step == step_disparo and controlador.estado == ESTADO_SEGUIR:
        if controlador.modo == "L2":
            # Lider freia bruscamente a ~21 m a frente enquanto ego trafega a ~11 m/s -> dispara FREAR_EMERGENCIA -> PARADO
            dist_l2 = max(16.0, (float(ego.speed) ** 2) / (2.0 * 4.7) + 5.5)
            cenario["lider_lento"].speed = 0.0
            cenario["lider_lento"].position = base.road.network.get_lane(ego.lane_index).position(s_ego + dist_l2, 0.0)
            cenario["obstaculo_emergencia"] = cenario["lider_lento"]
        else:
            dist_segura = max(24.0, (float(ego.speed) ** 2) / (2.0 * 4.2) + 12.0)
            obst = Vehicle.make_on_lane(
                base.road, (origem, destino, id_atual), longitudinal=s_ego + dist_segura, speed=10.0
            )
            base.road.vehicles.append(obst)
            cenario["obstaculo_emergencia"] = obst
        cenario["evento_disparado"] = True

    # Evento 2 (apenas L3): obstaculo parado adiante com faixas adjacentes bloqueadas -> forca FREAR_EMERGENCIA -> PARADO
    if controlador.modo == "L3" and (not cenario["bloqueio_l3"]) and step == 330 and controlador.estado == ESTADO_SEGUIR:
        dist_critica = (float(ego.speed) ** 2) / (2.0 * 4.6) + 6.5
        obst_l3 = Vehicle.make_on_lane(
            base.road, (origem, destino, id_atual), longitudinal=s_ego + dist_critica, speed=0.0
        )
        base.road.vehicles.append(obst_l3)
        for adj in (int(id_atual) - 1, int(id_atual) + 1):
            if 0 <= adj < int(base.config.get("lanes_count", 4)):
                base.road.vehicles.append(
                    Vehicle.make_on_lane(base.road, (origem, destino, adj), longitudinal=s_ego + 8.0, speed=float(ego.speed))
                )
        cenario["obstaculo_l3"] = obst_l3
        cenario["bloqueio_l3"] = True

    # Apos o ego permanecer parado por 16 steps (~3.2 s), o obstaculo acelera e libera a via
    if cenario["obstaculo_emergencia"] is not None and controlador.modo == "L2" and (not cenario["liberado"]):
        if controlador.estado == ESTADO_PARADO and controlador.passos_parado >= 16:
            cenario["obstaculo_emergencia"].speed = 26.0
            cenario["liberado"] = True
    if cenario["obstaculo_l3"] is not None and (not cenario["liberado_l3"]):
        if controlador.estado == ESTADO_PARADO and controlador.passos_parado >= 16:
            cenario["obstaculo_l3"].speed = 26.0
            cenario["liberado_l3"] = True


# Executa simulacao de 500 steps para um modo (L2 ou L3) coletando telemetria e capturas do feed
def executar_modo_fsm(modo, total_steps=500, seed=42):
    env = criar_ambiente_highway(render_mode="rgb_array", duracao=140)
    frames_estados = {}
    try:
        env.reset(seed=seed)
        cenario = configurar_cenario_trafego(env, modo)
        controlador = ControladorFSMHighway(env, modo=modo, vel_cruzeiro=25.0, vel_min_l3=18.0)

        for step in range(int(total_steps)):
            atualizar_eventos_trafego(env, cenario, step, controlador)
            acao, reg = controlador.calcular_acao(step)
            _, _, terminated, truncated, _ = env.step(acao)

            chave_estado = reg.estado
            if chave_estado not in frames_estados or (step in (15, 240) and chave_estado == ESTADO_SEGUIR):
                frame_rgb = env.render()
                if frame_rgb is not None:
                    frame_bgr = cv2.cvtColor(np.asarray(frame_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                    rotulo = f"[{modo}] step={step} | {chave_estado} | v={reg.velocidade_mps:.1f}m/s | d={reg.distancia_frente_m:.1f}m"
                    frames_estados[chave_estado] = (rotulo, frame_bgr)

            if terminated or truncated:
                break

        return controlador, frames_estados
    finally:
        env.close()


# Plota diagrama de Gantt comparativo dos estados da FSM (L2 vs L3) ao longo dos 500 steps
def plotar_gantt_estados(df_l2, df_l3, caminho_saida):
    import matplotlib.pyplot as plt

    paleta = {
        ESTADO_SEGUIR: "#2A9D8F",
        ESTADO_ULTRAPASSAR: "#E9C46A",
        ESTADO_FREAR: "#E76F51",
        ESTADO_PARADO: "#6C757D",
    }
    fig, axes = plt.subplots(2, 1, figsize=(13, 5.2), sharex=True)
    for ax, df, titulo in [
        (axes[0], df_l2, "Modo SAE L2 — LKA + ACC + AEB (sem ultrapassagem autonoma)"),
        (axes[1], df_l3, "Modo SAE L3 — LKA + ACC + Ultrapassagem Autonoma + AEB"),
    ]:
        estados = df["estado"].tolist()
        inicio = 0
        atual = estados[0]
        segmentos = []
        for i, est in enumerate(estados[1:], 1):
            if est != atual:
                segmentos.append((atual, inicio, i - inicio))
                atual = est
                inicio = i
        segmentos.append((atual, inicio, len(estados) - inicio))

        for est, ini, larg in segmentos:
            ax.broken_barh([(ini, larg)], (10, 8), facecolors=paleta[est], edgecolors="white", linewidth=0.9)
            if larg >= 24:
                ax.text(
                    ini + larg * 0.5,
                    14.0,
                    est.replace("_", " "),
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#111111" if est == ESTADO_ULTRAPASSAR else "#FFFFFF",
                )
        ax.set_ylim(6, 22)
        ax.set_yticks([])
        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)

    handles = [plt.Rectangle((0, 0), 1, 1, color=cor, label=est) for est, cor in paleta.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.99))
    axes[1].set_xlabel("Step de controle (dt = 0.20 s | 500 steps = 100 s)")
    axes[1].set_xlim(0, max(len(df_l2), len(df_l3)))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(caminho_saida, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    if args.auto:
        matplotlib.use("Agg")

    print("=== AT - Exercicio 1A: Simulador FSM SAE L2/L3 no highway-env (500 steps) ===")
    ctrl_l2, frames_l2 = executar_modo_fsm("L2", total_steps=args.steps, seed=42)
    ctrl_l3, frames_l3 = executar_modo_fsm("L3", total_steps=args.steps, seed=42)

    df_l2 = pd.DataFrame([asdict(r) for r in ctrl_l2.registros])
    df_l3 = pd.DataFrame([asdict(r) for r in ctrl_l3.registros])
    df_steps = pd.concat([df_l2, df_l3], ignore_index=True)
    df_trans = pd.DataFrame([asdict(t) for t in (ctrl_l2.transicoes + ctrl_l3.transicoes)])

    caminho_steps = BASE_DIR / "at-1a_steps_500.csv"
    caminho_trans = BASE_DIR / "at-1a_transicoes_500.csv"
    caminho_gantt = BASE_DIR / "at-1a_gantt_estados.png"
    caminho_feed = BASE_DIR / "at-1a_feed_fsm.png"

    df_steps.to_csv(caminho_steps, index=False)
    df_trans.to_csv(caminho_trans, index=False)
    plotar_gantt_estados(df_l2, df_l3, caminho_gantt)

    pares_feed = []
    for est in (ESTADO_SEGUIR, ESTADO_ULTRAPASSAR, ESTADO_FREAR, ESTADO_PARADO):
        if est in frames_l3:
            pares_feed.append(frames_l3[est])
        elif est in frames_l2:
            pares_feed.append(frames_l2[est])
    criar_painel_opencv(pares_feed, caminho_feed, largura=640, altura=220, colunas=2)

    print("\nModo | Steps | Transicoes | Vel. Media (m/s) | Ultrapassagens | Colisoes | Estados Visitados")
    print("----------------------------------------------------------------------------------------------")
    resumo = {}
    for modo, df_m, ctrl in [("L2", df_l2, ctrl_l2), ("L3", df_l3, ctrl_l3)]:
        n_ultra = sum(1 for t in ctrl.transicoes if t.atual == ESTADO_ULTRAPASSAR)
        vel_med = float(df_m["velocidade_mps"].mean())
        colisoes = int(df_m["colisao"].any())
        unicos = sorted(df_m["estado"].unique().tolist())
        print(
            f"{modo:<4} | {len(df_m):>5} | {len(ctrl.transicoes):>10} | {vel_med:>16.2f} | "
            f"{n_ultra:>14} | {colisoes:>8} | {', '.join(unicos)}"
        )
        resumo[modo] = {
            "steps": int(len(df_m)),
            "transicoes": int(len(ctrl.transicoes)),
            "vel_media_mps": round(vel_med, 3),
            "ultrapassagens": int(n_ultra),
            "colisoes": colisoes,
            "estados": unicos,
            "contagem_estados": {k: int(v) for k, v in df_m["estado"].value_counts().items()},
        }

    registrar_metricas_json("ex1a", resumo)
    print(
        f"\nArquivos salvos: {caminho_gantt.name}, {caminho_feed.name}, "
        f"{caminho_steps.name}, {caminho_trans.name}"
    )


if __name__ == "__main__":
    main()
