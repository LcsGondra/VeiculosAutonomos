import argparse
import matplotlib
import numpy as np
import pandas as pd
from utils import BASE_DIR, normalizar_angulo, registrar_metricas_json


# ======================================================================================
# EXERCICIO 2A: SIMULACAO LIDAR 2D 360 GRAUS (VELODYNE-16) E ODOMETRIA POR ICP (NUMPY)
# ======================================================================================
# Parametros fisicos do ambiente 2D (em metros):
#   - Recinto retangular com paredes e 8 pilares cilindricos que servem de geometria
#     estrutural para o ICP e como landmarks observaveis no EKF-SLAM (Exercicio 2B).
#   - Varredura planar de 360 graus com 360 raios (resolucao angular de 1 grau) e ruido
#     gaussiano aditivo na distancia com desvio padrao sigma = 0.05 m.
#   - Registro ICP ponto-a-ponto 2D resolvido por SVD (Kabsch/Umeyama) entre scans
#     consecutivos ao longo de 50 poses, acumulando as transformacoes relativas.
# ======================================================================================

LIMITES_MUNDO = (-8.0, 14.0, -8.0, 10.0)
LANDMARKS_REAIS = np.array(
    [
        [2.0, 2.0],
        [5.0, 5.0],
        [8.0, 2.0],
        [11.0, 6.0],
        [11.0, -3.0],
        [7.0, -5.0],
        [3.0, -4.0],
        [-2.0, 5.0],
    ],
    dtype=float,
)
RAIO_LANDMARK_M = 0.28


# Gera trajetoria 2D suave [x, y, theta] de ground truth ao longo de n_scans poses
def gerar_poses_ground_truth(n_scans=50):
    poses = []
    for i in range(int(n_scans)):
        x = 0.14 * i
        y = 0.65 * (1.0 - np.cos(i / 11.5))
        dydx = (0.65 / 11.5 * np.sin(i / 11.5)) / 0.14
        theta = float(np.arctan(dydx))
        poses.append([x, y, theta])
    return np.asarray(poses, dtype=float)


# Converte distancias e angulos locais do LiDAR para pontos cartesianos [x, y]
def polar_para_cartesiano(ranges, angulos):
    return np.column_stack((ranges * np.cos(angulos), ranges * np.sin(angulos)))


# Transforma nuvem de pontos do referencial local do sensor para o referencial global
def transformar_pontos(pontos, pose):
    x, y, theta = np.asarray(pose, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    return np.asarray(pontos, dtype=float) @ rot.T + np.array([x, y], dtype=float)


# Simula um scan LiDAR 2D 360 graus com 360 raios por raycasting analitico + ruido sigma=0.05 m
def simular_scan_lidar(pose, n_raios=360, sigma_ruido=0.05, alcance_max=16.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    x, y, theta = np.asarray(pose, dtype=float)
    angulos = np.linspace(-np.pi, np.pi, int(n_raios), endpoint=False)
    ang_globais = angulos + theta
    dx, dy = np.cos(ang_globais), np.sin(ang_globais)
    xmin, xmax, ymin, ymax = LIMITES_MUNDO

    tx = np.full(n_raios, alcance_max, dtype=float)
    ty = np.full(n_raios, alcance_max, dtype=float)
    tx[dx > 1e-9] = (xmax - x) / dx[dx > 1e-9]
    tx[dx < -1e-9] = (xmin - x) / dx[dx < -1e-9]
    ty[dy > 1e-9] = (ymax - y) / dy[dy > 1e-9]
    ty[dy < -1e-9] = (ymin - y) / dy[dy < -1e-9]
    ranges = np.minimum(
        alcance_max,
        np.minimum(np.where(tx > 0.0, tx, alcance_max), np.where(ty > 0.0, ty, alcance_max)),
    )

    # Intersecao analitica raio-circulo para cada pilar/landmark do ambiente
    for cx, cy in LANDMARKS_REAIS:
        ox, oy = x - cx, y - cy
        b = dx * ox + dy * oy
        c = ox * ox + oy * oy - RAIO_LANDMARK_M ** 2
        disc = b * b - c
        t_hit = -b - np.sqrt(np.maximum(disc, 0.0))
        valido = (disc >= 0.0) & (t_hit > 0.0)
        ranges = np.minimum(ranges, np.where(valido, t_hit, alcance_max))

    ranges_ruidosos = np.maximum(0.05, np.minimum(ranges, alcance_max) + rng.normal(0.0, sigma_ruido, n_raios))
    pontos = polar_para_cartesiano(ranges_ruidosos, angulos)
    return angulos, ranges_ruidosos, pontos


# Encontra transformacao rigida 2D (R, t) otima por SVD minimizando ||R*P + t - Q||^2
def melhor_transformacao_2d_svd(origem, destino):
    p = np.asarray(origem, dtype=float)
    q = np.asarray(destino, dtype=float)
    p_med, q_med = p.mean(axis=0), q.mean(axis=0)
    h_mat = (p - p_med).T @ (q - q_med)
    u, _, vt = np.linalg.svd(h_mat)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0.0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    transl = q_med - rot @ p_med
    return rot, transl


# Busca correspondencias por vizinho mais proximo em 2D usando vetorizacao NumPy
def correspondencias_mais_proximas(origem, destino):
    diff = origem[:, None, :] - destino[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    idx = np.argmin(d2, axis=1)
    dists = np.sqrt(d2[np.arange(len(origem)), idx])
    return idx, dists


# Executa ICP ponto-a-ponto 2D levando nuvem source (scan k) para target (scan k-1)
def executar_icp_2d(
    source,
    target,
    max_iter=35,
    dist_max_corr=0.90,
    tolerancia=1e-6,
    chute_inicial=(0.14, 0.0, 0.0),
):
    orig = np.asarray(source, dtype=float)
    tgt = np.asarray(target, dtype=float)
    gx, gy, gth = [float(v) for v in chute_inicial]
    c0, s0 = np.cos(gth), np.sin(gth)
    r_tot = np.array([[c0, -s0], [s0, c0]], dtype=float)
    t_tot = np.array([gx, gy], dtype=float)
    alinhada = orig @ r_tot.T + t_tot

    rmse_ant = float("inf")
    rmse = float("inf")
    inliers = 0
    iters = 0
    for it in range(int(max_iter)):
        iters = it + 1
        idx, dists = correspondencias_mais_proximas(alinhada, tgt)
        masc = dists < dist_max_corr
        inliers = int(np.sum(masc))
        if inliers < 8:
            break
        p_in = alinhada[masc]
        q_in = tgt[idx[masc]]
        r_d, t_d = melhor_transformacao_2d_svd(p_in, q_in)
        alinhada = alinhada @ r_d.T + t_d
        r_tot = r_d @ r_tot
        t_tot = r_d @ t_tot + t_d
        res = alinhada[masc] - q_in
        rmse = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
        if abs(rmse_ant - rmse) < tolerancia:
            break
        rmse_ant = rmse

    theta = float(np.arctan2(r_tot[1, 0], r_tot[0, 0]))
    fitness = inliers / float(max(len(orig), 1))
    return {
        "R": r_tot,
        "t": t_tot,
        "theta": theta,
        "rmse": rmse,
        "fitness": fitness,
        "inliers": inliers,
        "iteracoes": iters,
        "alinhada": alinhada,
    }


# Compoe deslocamento relativo local [dx, dy, dtheta] sobre pose global [x, y, theta]
def compor_pose(pose, dx, dy, dtheta):
    x, y, theta = np.asarray(pose, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    return np.array(
        [
            x + c * dx - s * dy,
            y + s * dx + c * dy,
            normalizar_angulo(theta + dtheta),
        ],
        dtype=float,
    )


# Plota mapa 2D acumulado de pontos, comparacao GT vs ICP, registro de um par e drift por scan
def plotar_resultados_icp(poses_gt, poses_icp, nuvens_locais, par_exemplo, erros_pos, caminho_saida):
    import matplotlib.pyplot as plt

    mapa_acum = np.vstack([transformar_pontos(pts, pose) for pts, pose in zip(nuvens_locais, poses_icp)])
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    # Painel 1: Mapa 2D acumulado e trajeto estimado vs ground truth
    ax = axes[0]
    ax.scatter(mapa_acum[:, 0], mapa_acum[:, 1], s=1.0, alpha=0.22, color="#457B9D", label="Mapa 2D acumulado (ICP)")
    ax.plot(poses_gt[:, 0], poses_gt[:, 1], "g-", linewidth=2.2, label="Ground Truth")
    ax.plot(poses_icp[:, 0], poses_icp[:, 1], "r--", linewidth=2.0, label="Odometria ICP")
    ax.scatter(LANDMARKS_REAIS[:, 0], LANDMARKS_REAIS[:, 1], marker="x", s=45, color="#111111", label="Pilares reais")
    ax.set_aspect("equal")
    ax.set_xlabel("x global (m)")
    ax.set_ylabel("y global (m)")
    ax.set_title("Mapa 2D Acumulado e Trajeto (50 Scans)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    # Painel 2: Registro ICP entre dois scans consecutivos (Scan 0 e Scan 1)
    ax = axes[1]
    src, tgt, alinh = par_exemplo
    ax.scatter(tgt[:, 0], tgt[:, 1], s=7, color="#264653", label="Scan k-1 (target)")
    ax.scatter(src[:, 0], src[:, 1], s=7, alpha=0.45, color="#E76F51", label="Scan k (antes ICP)")
    ax.scatter(alinh[:, 0], alinh[:, 1], s=7, alpha=0.65, color="#2A9D8F", label="Scan k (apos ICP)")
    ax.set_aspect("equal")
    ax.set_xlabel("x local (m)")
    ax.set_ylabel("y local (m)")
    ax.set_title("Registro ICP de Dois Scans Consecutivos")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8)

    # Painel 3: Curva de drift acumulado (erro euclidiano de posicao em metros)
    ax = axes[2]
    scans_idx = np.arange(len(erros_pos))
    ax.plot(scans_idx, erros_pos, color="#C0392B", linewidth=2.0, marker="o", markersize=2.8, label="Erro posicao ICP")
    ax.fill_between(scans_idx, 0.0, erros_pos, color="#E76F51", alpha=0.18)
    ax.set_xlabel("Indice do Scan")
    ax.set_ylabel("Erro de Drift Acumulado (m)")
    ax.set_title(f"Drift Acumulado vs Ground Truth (Final={erros_pos[-1]:.3f} m)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--scans", type=int, default=50)
    parser.add_argument("--rays", type=int, default=360)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.auto:
        matplotlib.use("Agg")

    print("=== AT - Exercicio 2A: LiDAR 2D 360 graus (sigma=0.05 m) e Odometria ICP (50 scans) ===")
    rng = np.random.default_rng(args.seed)
    poses_gt = gerar_poses_ground_truth(args.scans)

    angulos_ref = None
    ranges_list = []
    nuvens_list = []
    for pose in poses_gt:
        ang, rngs, pts = simular_scan_lidar(pose, n_raios=args.rays, sigma_ruido=args.sigma, rng=rng)
        angulos_ref = ang
        ranges_list.append(rngs)
        nuvens_list.append(pts)

    poses_icp = [poses_gt[0].copy()]
    controles = []
    linhas_csv = [
        {
            "scan": 0,
            "gt_x": round(float(poses_gt[0, 0]), 4),
            "gt_y": round(float(poses_gt[0, 1]), 4),
            "gt_theta": round(float(poses_gt[0, 2]), 4),
            "icp_x": round(float(poses_gt[0, 0]), 4),
            "icp_y": round(float(poses_gt[0, 1]), 4),
            "icp_theta": round(float(poses_gt[0, 2]), 4),
            "erro_posicao_m": 0.0,
            "erro_heading_deg": 0.0,
            "icp_rmse_m": 0.0,
            "icp_fitness": 1.0,
            "icp_iteracoes": 0,
        }
    ]
    par_exemplo = None

    for k in range(1, args.scans):
        res = executar_icp_2d(nuvens_list[k], nuvens_list[k - 1])
        if k == 1:
            par_exemplo = (nuvens_list[1], nuvens_list[0], res["alinhada"])
        u = np.array([res["t"][0], res["t"][1], res["theta"]], dtype=float)
        controles.append(u)
        nova_pose = compor_pose(poses_icp[-1], u[0], u[1], u[2])
        poses_icp.append(nova_pose)

        err_pos = float(np.linalg.norm(nova_pose[:2] - poses_gt[k, :2]))
        err_h = abs(np.degrees(normalizar_angulo(nova_pose[2] - poses_gt[k, 2])))
        linhas_csv.append(
            {
                "scan": k,
                "gt_x": round(float(poses_gt[k, 0]), 4),
                "gt_y": round(float(poses_gt[k, 1]), 4),
                "gt_theta": round(float(poses_gt[k, 2]), 4),
                "icp_x": round(float(nova_pose[0]), 4),
                "icp_y": round(float(nova_pose[1]), 4),
                "icp_theta": round(float(nova_pose[2]), 4),
                "erro_posicao_m": round(err_pos, 4),
                "erro_heading_deg": round(err_h, 3),
                "icp_rmse_m": round(res["rmse"], 4),
                "icp_fitness": round(res["fitness"], 4),
                "icp_iteracoes": int(res["iteracoes"]),
            }
        )

    poses_icp_arr = np.asarray(poses_icp, dtype=float)
    controles_arr = np.asarray(controles, dtype=float)
    erros_pos = np.linalg.norm(poses_icp_arr[:, :2] - poses_gt[:, :2], axis=1)
    erros_ang_deg = np.abs(np.degrees([normalizar_angulo(a - b) for a, b in zip(poses_icp_arr[:, 2], poses_gt[:, 2])]))
    comp_traj = float(np.sum(np.linalg.norm(np.diff(poses_gt[:, :2], axis=0), axis=1)))

    df_icp = pd.DataFrame(linhas_csv)
    caminho_csv = BASE_DIR / "at-2a_icp_metricas.csv"
    caminho_fig = BASE_DIR / "at-2a_mapa_icp_drift.png"
    caminho_npz = BASE_DIR / "at-2a_scans_lidar.npz"

    df_icp.to_csv(caminho_csv, index=False)
    plotar_resultados_icp(poses_gt, poses_icp_arr, nuvens_list, par_exemplo, erros_pos, caminho_fig)
    np.savez_compressed(
        caminho_npz,
        poses_gt=poses_gt,
        poses_icp=poses_icp_arr,
        controls_icp=controles_arr,
        angles=angulos_ref,
        ranges=np.asarray(ranges_list, dtype=float),
        points=np.asarray(nuvens_list, dtype=float),
        landmarks_reais=LANDMARKS_REAIS,
        limites_mundo=np.asarray(LIMITES_MUNDO, dtype=float),
    )

    erro_medio = float(np.mean(erros_pos))
    erro_rmse = float(np.sqrt(np.mean(erros_pos ** 2)))
    erro_max = float(np.max(erros_pos))
    erro_final = float(erros_pos[-1])
    drift_pct = 100.0 * erro_final / max(comp_traj, 1e-6)
    rmse_reg_medio = float(df_icp.loc[df_icp["scan"] > 0, "icp_rmse_m"].mean())
    fitness_medio = float(df_icp.loc[df_icp["scan"] > 0, "icp_fitness"].mean())

    print(f"Scans simulados             : {args.scans} ({args.rays} raios/scan, 360 graus, sigma={args.sigma:.2f} m)")
    print(f"Comprimento trajeto GT      : {comp_traj:.3f} m")
    print(f"RMSE medio de registro ICP  : {rmse_reg_medio:.4f} m | Fitness medio: {fitness_medio * 100.0:.2f}%")
    print(f"Erro medio de posicao (ICP) : {erro_medio:.4f} m | RMSE trajetoria: {erro_rmse:.4f} m")
    print(f"Erro maximo de posicao (ICP): {erro_max:.4f} m | Erro medio heading: {float(np.mean(erros_ang_deg)):.2f} graus")
    print(f"Drift acumulado final (ICP) : {erro_final:.4f} m ({drift_pct:.2f}% da distancia percorrida)")
    print(f"Pose final GT vs ICP        : GT=({poses_gt[-1, 0]:.3f}, {poses_gt[-1, 1]:.3f}) | ICP=({poses_icp_arr[-1, 0]:.3f}, {poses_icp_arr[-1, 1]:.3f})")

    registrar_metricas_json(
        "ex2a",
        {
            "n_scans": int(args.scans),
            "n_raios": int(args.rays),
            "sigma_m": float(args.sigma),
            "comprimento_gt_m": round(comp_traj, 3),
            "icp_rmse_registro_m": round(rmse_reg_medio, 4),
            "icp_fitness_pct": round(fitness_medio * 100.0, 2),
            "erro_medio_m": round(erro_medio, 4),
            "erro_rmse_m": round(erro_rmse, 4),
            "erro_max_m": round(erro_max, 4),
            "drift_final_m": round(erro_final, 4),
            "drift_relativo_pct": round(drift_pct, 2),
            "erro_heading_medio_deg": round(float(np.mean(erros_ang_deg)), 2),
        },
    )
    print(f"\nArquivos salvos: {caminho_fig.name}, {caminho_csv.name}, {caminho_npz.name}")


if __name__ == "__main__":
    main()
