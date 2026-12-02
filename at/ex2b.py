import argparse
import subprocess
import sys
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from utils import BASE_DIR, normalizar_angulo, registrar_metricas_json


# ======================================================================================
# EXERCICIO 2B: EKF-SLAM 2D COM LANDMARKS, ELIPSES DE COVARIANCIA E GRAPH-SLAM
# ======================================================================================
# Pipeline executado sobre os exatos 50 scans LiDAR gerados no Exercicio 2A:
#   1. Deteccao de landmarks: segmentacao por descontinuidades entre retornos angulares
#      consecutivos + ajuste de circulo por minimos quadrados para isolar os centros dos
#      pilares cilindricos do ambiente.
#   2. Associacao de dados: vizinho mais proximo no referencial global com gate de 0.85 m.
#   3. EKF-SLAM 2D: estado aumentado mu = [x, y, theta, l1_x, l1_y, ..., lN_x, lN_y]^T
#      e matriz de covariancia P de dimensao (3+2N)x(3+2N), atualizada na forma de Joseph.
#
# LIMITACOES DO EKF-SLAM EM AMBIENTES COM MUITOS LANDMARKS VS GRAPH-SLAM:
#   1. Complexidade quadratica O(N^2): cada passo de atualizacao exige operar sobre a
#      matriz densa de covariancia P de tamanho (3+2N)x(3+2N). Com milhares de landmarks
#      em um campus ou cidade, o custo computacional e de memoria torna-se inviavel em
#      tempo real.
#   2. Linearizacao irreversivel (Jacobianas G e H): erros de linearizacao em grandes
#      curvas ou fechamentos de loop ficam "congelados" na estimativa atual, causando
#      inconsistencia estatistica (superconfianca/subestimacao da covariancia).
#   3. Fragilidade da associacao de dados: uma associacao incorreta (falso positivo)
#      corrompe irreversivelmente todo o vetor de estado e as correlacoes cruzadas.
#   4. Como o Graph-SLAM resolve: representa poses e landmarks como nos de um grafo
#      esparso e medicoes/odometria/loop closures como arestas (restricoes). A matriz
#      de informacao (Hessiana H = J^T Omega J) e altamente esparsa, permitindo resolver
#      o sistema em tempo quase linear O(N) via fatoracao esparsa de Cholesky/QR (g2o,
#      GTSAM, Ceres), relinearizar toda a trajetoria simultaneamente apos loop closure
#      e empregar nucleos robustos (Huber/Cauchy) para rejeitar outliers de associacao.
# ======================================================================================


# Segmenta clusters no scan LiDAR e ajusta circulos por minimos quadrados para extrair landmarks
def detectar_landmarks_circulares(
    pontos,
    limiar_salto=0.75,
    min_pontos=4,
    max_pontos=26,
    raio_min=0.14,
    raio_max=0.45,
    residuo_max=0.025,
):
    pts = np.asarray(pontos, dtype=float)
    if len(pts) < min_pontos:
        return np.empty((0, 2), dtype=float)

    saltos = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    grupos = np.split(pts, np.where(saltos > limiar_salto)[0] + 1)
    if len(grupos) > 1 and np.linalg.norm(grupos[0][0] - grupos[-1][-1]) < limiar_salto:
        grupos[0] = np.vstack((grupos[-1], grupos[0]))
        grupos = grupos[:-1]

    centros = []
    for grp in grupos:
        if not (min_pontos <= len(grp) <= max_pontos):
            continue
        mat_a = np.column_stack((2.0 * grp[:, 0], 2.0 * grp[:, 1], np.ones(len(grp))))
        vet_b = np.sum(grp ** 2, axis=1)
        sol, *_ = np.linalg.lstsq(mat_a, vet_b, rcond=None)
        cx, cy, c_val = sol
        raio = float(np.sqrt(max(c_val + cx * cx + cy * cy, 0.0)))
        residuo = float(np.mean((np.linalg.norm(grp - np.array([cx, cy]), axis=1) - raio) ** 2))
        if raio_min < raio < raio_max and residuo < residuo_max:
            centros.append([cx, cy])
    return np.asarray(centros, dtype=float).reshape(-1, 2)


# Associa observacao global ao landmark do mapa mais proximo dentro do limiar (gate)
def associar_landmark_mais_proximo(obs_global, mapa_landmarks, gate=0.85):
    if len(mapa_landmarks) == 0:
        return None, float("inf")
    dists = np.linalg.norm(mapa_landmarks - obs_global, axis=1)
    idx = int(np.argmin(dists))
    dist = float(dists[idx])
    return (idx if dist < gate else None), dist


# Implementacao completa de EKF-SLAM 2D com vetor de estado conjunto [pose, landmarks]
class EKFSLAM2D:
    def __init__(
        self,
        pose_inicial,
        desvio_mov=(0.025, 0.025, 0.012),
        desvio_med=(0.16, 0.07),
        gate_associacao=0.85,
    ):
        self.mu = np.asarray(pose_inicial, dtype=float).copy()
        self.P = np.diag([0.02 ** 2, 0.02 ** 2, 0.01 ** 2])
        self.Q = np.diag(np.asarray(desvio_mov, dtype=float) ** 2)
        self.R = np.diag(np.asarray(desvio_med, dtype=float) ** 2)
        self.gate = float(gate_associacao)

    @property
    def pose(self):
        return self.mu[:3].copy()

    @property
    def landmarks(self):
        return self.mu[3:].reshape(-1, 2).copy()

    # Etapa de predicao usando o deslocamento relativo [dx, dy, dtheta] vindo do ICP
    def predizer(self, controle):
        dx, dy, dtheta = np.asarray(controle, dtype=float)
        theta = float(self.mu[2])
        c, s = np.cos(theta), np.sin(theta)
        self.mu[0] += c * dx - s * dy
        self.mu[1] += s * dx + c * dy
        self.mu[2] = normalizar_angulo(self.mu[2] + dtheta)

        n = len(self.mu)
        g_jac = np.eye(n)
        g_jac[0, 2] = -s * dx - c * dy
        g_jac[1, 2] = c * dx - s * dy
        fx = np.zeros((3, n))
        fx[:, :3] = np.eye(3)
        self.P = g_jac @ self.P @ g_jac.T + fx.T @ self.Q @ fx
        self.P = 0.5 * (self.P + self.P.T)

    # Amplia estado mu e matriz de covariancia P ao descobrir um novo landmark
    def _inserir_landmark(self, z_xy_local):
        lx, ly = np.asarray(z_xy_local, dtype=float)
        r = float(np.hypot(lx, ly))
        ang = float(self.mu[2] + np.arctan2(ly, lx))
        novo_lm = np.array([self.mu[0] + r * np.cos(ang), self.mu[1] + r * np.sin(ang)], dtype=float)

        n_ant = len(self.mu)
        gx = np.array([[1.0, 0.0, -r * np.sin(ang)], [0.0, 1.0, r * np.cos(ang)]], dtype=float)
        gz = np.array([[np.cos(ang), -r * np.sin(ang)], [np.sin(ang), r * np.cos(ang)]], dtype=float)
        cruz = self.P[:, :3] @ gx.T

        p_nova = np.zeros((n_ant + 2, n_ant + 2), dtype=float)
        p_nova[:n_ant, :n_ant] = self.P
        p_nova[:n_ant, n_ant:] = cruz
        p_nova[n_ant:, :n_ant] = cruz.T
        p_nova[n_ant:, n_ant:] = gx @ self.P[:3, :3] @ gx.T + gz @ self.R @ gz.T

        self.mu = np.r_[self.mu, novo_lm]
        self.P = 0.5 * (p_nova + p_nova.T)
        return (len(self.mu) - 3) // 2 - 1

    # Modelo de medicao polar [range, bearing] e Jacobiana H em relacao ao estado conjunto
    def _modelo_medicao(self, idx_lm):
        lx, ly = self.mu[3 + 2 * idx_lm : 5 + 2 * idx_lm]
        dx = lx - self.mu[0]
        dy = ly - self.mu[1]
        q = max(dx * dx + dy * dy, 1e-12)
        r = float(np.sqrt(q))
        h_pred = np.array([r, normalizar_angulo(np.arctan2(dy, dx) - self.mu[2])], dtype=float)

        h_jac = np.zeros((2, len(self.mu)), dtype=float)
        h_jac[0, 0], h_jac[0, 1] = -dx / r, -dy / r
        h_jac[1, 0], h_jac[1, 1], h_jac[1, 2] = dy / q, -dx / q, -1.0
        h_jac[0, 3 + 2 * idx_lm], h_jac[0, 4 + 2 * idx_lm] = dx / r, dy / r
        h_jac[1, 3 + 2 * idx_lm], h_jac[1, 4 + 2 * idx_lm] = -dy / q, dx / q
        return h_pred, h_jac

    # Etapa de atualizacao por observacoes locais de landmarks (forma de Joseph)
    def atualizar(self, obs_locais):
        usados = set()
        n_match = 0
        n_novos = 0
        for z_xy in np.asarray(obs_locais, dtype=float).reshape(-1, 2):
            r = float(np.linalg.norm(z_xy))
            if r < 1e-6:
                continue
            z = np.array([r, float(np.arctan2(z_xy[1], z_xy[0]))], dtype=float)

            c, s = np.cos(self.mu[2]), np.sin(self.mu[2])
            obs_global = self.mu[:2] + np.array([[c, -s], [s, c]]) @ z_xy
            idx, _ = associar_landmark_mais_proximo(obs_global, self.landmarks, self.gate)
            if idx in usados:
                idx = None
            if idx is None:
                idx = self._inserir_landmark(z_xy)
                usados.add(idx)
                n_novos += 1
                continue

            usados.add(idx)
            n_match += 1
            h_pred, h_jac = self._modelo_medicao(idx)
            inov = z - h_pred
            inov[1] = normalizar_angulo(inov[1])
            s_mat = h_jac @ self.P @ h_jac.T + self.R
            k_ganho = self.P @ h_jac.T @ np.linalg.inv(s_mat)
            self.mu = self.mu + k_ganho @ inov
            self.mu[2] = normalizar_angulo(self.mu[2])

            ident = np.eye(len(self.mu))
            ikh = ident - k_ganho @ h_jac
            self.P = ikh @ self.P @ ikh.T + k_ganho @ self.R @ k_ganho.T
            self.P = 0.5 * (self.P + self.P.T)
        return n_match, n_novos


# Desenha elipse de confianca 2-sigma a partir de uma submatriz de covariancia 2x2
def adicionar_elipse_covariancia(ax, centro, cov_2x2, cor, escala_sigma=2.0, label=None):
    autoval, autovec = np.linalg.eigh(cov_2x2)
    autoval = np.maximum(autoval, 1e-8)
    ordem = np.argsort(autoval)[::-1]
    autoval = autoval[ordem]
    autovec = autovec[:, ordem]
    angulo = float(np.degrees(np.arctan2(autovec[1, 0], autovec[0, 0])))
    largura = 2.0 * escala_sigma * float(np.sqrt(autoval[0]))
    altura = 2.0 * escala_sigma * float(np.sqrt(autoval[1]))
    elipse = Ellipse(
        xy=centro,
        width=largura,
        height=altura,
        angle=angulo,
        fill=False,
        edgecolor=cor,
        linewidth=1.5,
        alpha=0.85,
        label=label,
    )
    ax.add_patch(elipse)


# Plota mapa de landmarks com elipses de incerteza 2-sigma e comparacao de trajetos
def plotar_mapa_ekf(poses_gt, poses_icp, poses_ekf, landmarks_reais, ekf, caminho_saida):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.2, 6.4))
    ax.plot(poses_gt[:, 0], poses_gt[:, 1], "k-", linewidth=2.5, label="Ground Truth")
    ax.plot(poses_icp[:, 0], poses_icp[:, 1], "r--", linewidth=2.0, label="Odometria Pura (ICP)")
    ax.plot(poses_ekf[:, 0], poses_ekf[:, 1], color="#1D6FA5", linewidth=2.2, label="EKF-SLAM Corrigido")

    ax.scatter(
        landmarks_reais[:, 0],
        landmarks_reais[:, 1],
        marker="o",
        s=55,
        facecolors="none",
        edgecolors="#222222",
        linewidths=1.4,
        label="Landmarks Reais",
    )
    lms_est = ekf.landmarks
    if len(lms_est) > 0:
        ax.scatter(lms_est[:, 0], lms_est[:, 1], marker="x", s=65, color="#1E8449", linewidths=1.8, label="Landmarks EKF")
        for j, lm in enumerate(lms_est):
            cov_lm = ekf.P[3 + 2 * j : 5 + 2 * j, 3 + 2 * j : 5 + 2 * j]
            adicionar_elipse_covariancia(
                ax,
                lm,
                cov_lm,
                cor="#1E8449",
                escala_sigma=2.0,
                label="Elipse Covariancia 2σ (Landmarks)" if j == 0 else None,
            )

    # Elipse de incerteza 2-sigma da pose final do robo
    adicionar_elipse_covariancia(
        ax,
        poses_ekf[-1, :2],
        ekf.P[:2, :2],
        cor="#1D6FA5",
        escala_sigma=2.0,
        label="Elipse Covariancia 2σ (Pose Final)",
    )

    ax.set_aspect("equal")
    ax.set_xlabel("x global (m)")
    ax.set_ylabel("y global (m)")
    ax.set_title("EKF-SLAM 2D: Trajeto Corrigido, Landmarks e Elipses de Incerteza (2σ)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=170)
    plt.close(fig)


# Plota comparacao de erro de posicao (ICP vs EKF-SLAM) e evolucao da incerteza (traco de P_pose)
def plotar_erro_ekf_vs_icp(erros_icp, erros_ekf, tracos_pose, caminho_saida):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
    xs = np.arange(len(erros_icp))

    ax1.plot(xs, erros_icp, "r--", linewidth=2.0, label=f"Odometria ICP (medio={np.mean(erros_icp):.3f} m)")
    ax1.plot(xs, erros_ekf, color="#1D6FA5", linewidth=2.2, label=f"EKF-SLAM (medio={np.mean(erros_ekf):.3f} m)")
    ax1.fill_between(xs, erros_ekf, erros_icp, where=(erros_icp >= erros_ekf), color="#2A9D8F", alpha=0.16, label="Reducao de erro")
    ax1.set_xlabel("Indice do Scan")
    ax1.set_ylabel("Erro de Posicao vs Ground Truth (m)")
    ax1.set_title("Erro de Localizacao: Odometria ICP vs EKF-SLAM")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5)

    ax2.plot(xs, np.sqrt(tracos_pose), color="#7D3C98", linewidth=2.0, label="Incerteza radial sqrt(tr(P_xy))")
    ax2.set_xlabel("Indice do Scan")
    ax2.set_ylabel("Desvio Padrao Posicional Estimado (m)")
    ax2.set_title("Evolucao da Incerteza da Pose no EKF-SLAM")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    args = parser.parse_args()
    if args.auto:
        matplotlib.use("Agg")

    caminho_npz = BASE_DIR / "at-2a_scans_lidar.npz"
    if not caminho_npz.exists():
        subprocess.run([sys.executable, str(BASE_DIR / "ex2a.py"), "--auto"], check=True)

    dados = np.load(caminho_npz)
    poses_gt = dados["poses_gt"]
    poses_icp = dados["poses_icp"]
    controles_icp = dados["controls_icp"]
    nuvens = dados["points"]
    landmarks_reais = dados["landmarks_reais"]

    print("=== AT - Exercicio 2B: EKF-SLAM 2D com Landmarks e Elipses de Covariancia ===")
    ekf = EKFSLAM2D(poses_gt[0])

    poses_ekf = []
    tracos_pose = []
    linhas_csv = []
    for k in range(len(nuvens)):
        if k > 0:
            ekf.predizer(controles_icp[k - 1])
        obs_locais = detectar_landmarks_circulares(nuvens[k])
        n_match, n_novos = ekf.atualizar(obs_locais)
        pose_k = ekf.pose
        poses_ekf.append(pose_k)
        traco_xy = float(np.trace(ekf.P[:2, :2]))
        tracos_pose.append(traco_xy)

        err_icp = float(np.linalg.norm(poses_icp[k, :2] - poses_gt[k, :2]))
        err_ekf = float(np.linalg.norm(pose_k[:2] - poses_gt[k, :2]))
        linhas_csv.append(
            {
                "scan": k,
                "erro_icp_m": round(err_icp, 4),
                "erro_ekf_m": round(err_ekf, 4),
                "ekf_x": round(float(pose_k[0]), 4),
                "ekf_y": round(float(pose_k[1]), 4),
                "ekf_theta": round(float(pose_k[2]), 4),
                "landmarks_mapa": int(len(ekf.landmarks)),
                "obs_scan": int(len(obs_locais)),
                "matches": int(n_match),
                "novos": int(n_novos),
                "sigma_pose_m": round(float(np.sqrt(traco_xy)), 4),
            }
        )

    poses_ekf_arr = np.asarray(poses_ekf, dtype=float)
    erros_icp = np.linalg.norm(poses_icp[:, :2] - poses_gt[:, :2], axis=1)
    erros_ekf = np.linalg.norm(poses_ekf_arr[:, :2] - poses_gt[:, :2], axis=1)

    erro_medio_icp = float(np.mean(erros_icp))
    erro_medio_ekf = float(np.mean(erros_ekf))
    rmse_icp = float(np.sqrt(np.mean(erros_icp ** 2)))
    rmse_ekf = float(np.sqrt(np.mean(erros_ekf ** 2)))
    erro_final_icp = float(erros_icp[-1])
    erro_final_ekf = float(erros_ekf[-1])

    red_media_pct = 100.0 * (erro_medio_icp - erro_medio_ekf) / max(erro_medio_icp, 1e-9)
    red_rmse_pct = 100.0 * (rmse_icp - rmse_ekf) / max(rmse_icp, 1e-9)
    red_final_pct = 100.0 * (erro_final_icp - erro_final_ekf) / max(erro_final_icp, 1e-9)

    # Erro medio de mapeamento dos landmarks estimados frente aos pilares reais mais proximos
    erros_lm = []
    for lm in ekf.landmarks:
        erros_lm.append(float(np.min(np.linalg.norm(landmarks_reais - lm, axis=1))))
    erro_medio_lm = float(np.mean(erros_lm)) if erros_lm else 0.0

    df_ekf = pd.DataFrame(linhas_csv)
    caminho_csv = BASE_DIR / "at-2b_ekf_metricas.csv"
    caminho_mapa = BASE_DIR / "at-2b_ekf_slam_elipses.png"
    caminho_err = BASE_DIR / "at-2b_erro_ekf_vs_icp.png"

    df_ekf.to_csv(caminho_csv, index=False)
    plotar_mapa_ekf(poses_gt, poses_icp, poses_ekf_arr, landmarks_reais, ekf, caminho_mapa)
    plotar_erro_ekf_vs_icp(erros_icp, erros_ekf, tracos_pose, caminho_err)

    print(f"Landmarks mapeados no EKF   : {len(ekf.landmarks)} (reais={len(landmarks_reais)}) | Erro medio mapa={erro_medio_lm:.4f} m")
    print(f"Erro medio (ICP -> EKF)     : {erro_medio_icp:.4f} m -> {erro_medio_ekf:.4f} m (reducao de {red_media_pct:.2f}%)")
    print(f"RMSE trajeto (ICP -> EKF)   : {rmse_icp:.4f} m -> {rmse_ekf:.4f} m (reducao de {red_rmse_pct:.2f}%)")
    print(f"Erro final (ICP -> EKF)     : {erro_final_icp:.4f} m -> {erro_final_ekf:.4f} m (reducao de {red_final_pct:.2f}%)")
    print(f"Dimensao final covariancia P: {ekf.P.shape[0]}x{ekf.P.shape[1]} | Incerteza final pose={np.sqrt(tracos_pose[-1]):.4f} m")

    registrar_metricas_json(
        "ex2b",
        {
            "landmarks_mapeados": int(len(ekf.landmarks)),
            "landmarks_reais": int(len(landmarks_reais)),
            "erro_medio_landmarks_m": round(erro_medio_lm, 4),
            "erro_medio_icp_m": round(erro_medio_icp, 4),
            "erro_medio_ekf_m": round(erro_medio_ekf, 4),
            "reducao_erro_medio_pct": round(red_media_pct, 2),
            "rmse_icp_m": round(rmse_icp, 4),
            "rmse_ekf_m": round(rmse_ekf, 4),
            "reducao_rmse_pct": round(red_rmse_pct, 2),
            "erro_final_icp_m": round(erro_final_icp, 4),
            "erro_final_ekf_m": round(erro_final_ekf, 4),
            "reducao_erro_final_pct": round(red_final_pct, 2),
            "dim_covariancia": int(ekf.P.shape[0]),
            "sigma_pose_final_m": round(float(np.sqrt(tracos_pose[-1])), 4),
        },
    )
    print(f"\nArquivos salvos: {caminho_mapa.name}, {caminho_err.name}, {caminho_csv.name}")


if __name__ == "__main__":
    main()
