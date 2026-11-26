import argparse
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from ex3a import (
    acao_perito,
    capturar_layout_topdown,
    coletar_demonstracoes,
    construir_cnn_bc,
    criar_ambiente_bc,
    dividir_por_episodio,
    extrair_frame_bgr,
    prever_acao_rapida,
)
from utils import (
    BASE_DIR,
    anotar_deteccoes_camera,
    carregar_modelo_yolo,
    criar_painel_opencv,
    preprocessar_dave2,
)


# Executa rollout DAgger (mistura beta=0.50 perito/BC) em curvas aleatorias com trafego coletando estados de alto erro
def coletar_dagger_curvas(modelo_bc, mapa="CSCC", steps_rollout=1000, fracao_top_erro=0.60, seed_base=400, trafego=0.12, beta=0.50, resolucao=(480, 288)):
    env = criar_ambiente_bc(mapa=mapa, horizonte=300, semente=0, trafego=trafego, resolucao=resolucao)
    rng = np.random.default_rng(seed_base)
    candidatos = []
    ep = 0
    try:
        obs, _ = env.reset(seed=seed_base + ep)
        for _ in range(steps_rollout):
            frame_bgr = extrair_frame_bgr(obs)
            x_proc = preprocessar_dave2(frame_bgr, largura=160, altura=66)
            pred = prever_acao_rapida(modelo_bc, frame_bgr)
            exp_act = acao_perito(env.agent)
            erro_mse = float(np.mean((pred - exp_act) ** 2))
            erro_steer = float(abs(pred[0] - exp_act[0]))
            candidatos.append((erro_mse, erro_steer, x_proc, exp_act))

            # Mistura DAgger (Ross et al.): combina visitas da politica BC com recuperacao do perito ao longo da curva
            acao_exec = exp_act if float(rng.random()) < beta else pred
            obs, _, done, trunc, _ = env.step(acao_exec)
            if done or trunc:
                ep += 1
                obs, _ = env.reset(seed=seed_base + ep)
    finally:
        env.close()

    candidatos.sort(key=lambda item: item[0], reverse=True)
    qtd_sel = max(1, int(len(candidatos) * fracao_top_erro))
    selecionados = candidatos[:qtd_sel]
    xs_novo = np.asarray([c[2] for c in selecionados], dtype=np.float32)
    ys_novo = np.asarray([c[3] for c in selecionados], dtype=np.float32)
    mae_steer_medio = float(np.mean([c[1] for c in candidatos]))
    mae_steer_top = float(np.mean([c[1] for c in selecionados]))
    return xs_novo, ys_novo, mae_steer_medio, mae_steer_top


# Avalia politica BC + erro de steering contra perito, capturando deteccoes da camera e layout top-down
def avaliar_bc_com_mae(
    modelo_bc,
    mapa,
    nome_cenario,
    modelo_yolo=None,
    seeds=(301, 302, 303, 304, 305),
    max_steps=300,
    trafego=0.12,
    max_topdowns=2,
    max_cam_frames=2,
):
    res_cam = (480, 288)
    env = criar_ambiente_bc(mapa=mapa, horizonte=max_steps, semente=0, trafego=trafego, resolucao=res_cam)
    registros = []
    erros_steer = []
    paineis_td = []
    frames_cam_det = []
    frames_cam_fb = []
    try:
        for ep_idx, seed in enumerate(seeds, start=1):
            obs, _ = env.reset(seed=int(seed))
            qtd_veiculos = len(env.engine.traffic_manager.vehicles) if hasattr(env.engine, "traffic_manager") else 0
            pos_ant = np.array(env.agent.position[:2], dtype=np.float64)
            dist_total = 0.0
            colisoes = 0
            colisao_anterior = False
            steps_na_faixa = 0
            steps_ep = 0
            erros_ep = []

            if "Aval Reta" in nome_cenario:
                tag = "Reta"
            elif "Antes" in nome_cenario:
                tag = "Antes DAgger"
            else:
                tag = "Apos DAgger"

            for st in range(max_steps):
                frame_bgr = extrair_frame_bgr(obs)
                pred = prever_acao_rapida(modelo_bc, frame_bgr)
                exp_act = acao_perito(env.agent)
                erros_ep.append(float(abs(pred[0] - exp_act[0])))

                if modelo_yolo is not None and max_cam_frames > 0 and st % 12 == 6 and (len(frames_cam_det) < max_cam_frames * 3):
                    vis_det, dets, n_faixas = anotar_deteccoes_camera(
                        frame_bgr,
                        modelo_yolo,
                        steering=pred[0],
                        throttle=pred[1],
                        steering_ref=exp_act[0],
                        conf_min=0.16,
                    )
                    lbl = f"{tag} s={seed} | Obj={len(dets)} BC={pred[0]:+.2f} Exp={exp_act[0]:+.2f}"
                    if len(dets) > 0:
                        frames_cam_det.append((lbl, vis_det))
                    elif len(frames_cam_fb) < max_cam_frames:
                        frames_cam_fb.append((lbl, vis_det))

                obs, _, done, trunc, info = env.step(pred)
                steps_ep += 1

                pos_atual = np.array(env.agent.position[:2], dtype=np.float64)
                dist_total += float(np.linalg.norm(pos_atual - pos_ant))
                pos_ant = pos_atual

                bateu = bool(
                    info.get("crash_vehicle", False)
                    or info.get("crash_object", False)
                    or info.get("crash_sidewalk", False)
                    or info.get("crash", False)
                )
                if bateu and not colisao_anterior:
                    colisoes += 1
                colisao_anterior = bateu

                na_faixa = bool(getattr(env.agent, "on_lane", not bool(info.get("out_of_road", False))))
                if na_faixa:
                    steps_na_faixa += 1
                if done or trunc:
                    break

            if len(paineis_td) < max_topdowns:
                td = capturar_layout_topdown(env, tamanho=(480, 480), scaling=2.0)
                paineis_td.append((f"{tag} (s={seed} | {qtd_veiculos} carros | {dist_total:.0f}m)", td))

            erros_steer.extend(erros_ep)
            registros.append(
                {
                    "politica": nome_cenario,
                    "episodio": ep_idx,
                    "seed": int(seed),
                    "veiculos_trafego": int(qtd_veiculos),
                    "steps": steps_ep,
                    "distancia_m": round(dist_total, 2),
                    "colisoes": int(colisoes),
                    "taxa_faixa_pct": round((steps_na_faixa / max(steps_ep, 1)) * 100.0, 2),
                    "mae_steer_vs_perito": round(float(np.mean(erros_ep)) if erros_ep else 0.0, 4),
                }
            )
    finally:
        env.close()

    sel_cam = []
    if max_cam_frames > 0:
        if len(frames_cam_det) >= max_cam_frames:
            idxs = np.linspace(0, len(frames_cam_det) - 1, max_cam_frames, dtype=int)
            sel_cam = [frames_cam_det[int(i)] for i in idxs]
        else:
            sel_cam = (frames_cam_det + frames_cam_fb)[:max_cam_frames]

    return registros, float(np.mean(erros_steer)) if erros_steer else 0.0, paineis_td, sel_cam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--steps_reta", type=int, default=1200)
    parser.add_argument("--epochs_base", type=int, default=14)
    args = parser.parse_args()

    if args.auto:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tf.keras.utils.set_random_seed(42)
    modelo_yolo = carregar_modelo_yolo()

    # 1) Treina modelo apenas com demonstracoes em pista reta (SSSSSS) em 480x288 com trafego ativo
    x_reta, y_reta, g_reta = coletar_demonstracoes(
        mapa="SSSSSS",
        total_steps=int(args.steps_reta),
        horizonte=350,
        seed_base=10,
        trafego=0.12,
        retornar_grupos=True,
        resolucao=(480, 288),
    )
    x_tr_r, y_tr_r, x_va_r, y_va_r = dividir_por_episodio(x_reta, y_reta, g_reta, frac_val=0.20, seed=42)
    modelo = construir_cnn_bc(input_shape=x_reta.shape[1:], lr=1e-3)
    modelo.fit(
        x_tr_r,
        y_tr_r,
        validation_data=(x_va_r, y_va_r),
        epochs=int(args.epochs_base),
        batch_size=32,
        shuffle=True,
        verbose=0,
    )

    seeds_eval = (301, 302, 303, 304, 305)
    reg_reta, _, td_reta, _ = avaliar_bc_com_mae(
        modelo, "SSSSSS", "BC (Treino Reta -> Aval Reta)", seeds=seeds_eval, max_steps=300, trafego=0.12, max_topdowns=1, max_cam_frames=0
    )
    # Avaliacao fora da distribuicao em rotas procedurais aleatorias com curvas e trafego (map="CSCC")
    reg_antes_dagger, _, td_antes, cam_antes = avaliar_bc_com_mae(
        modelo,
        "CSCC",
        "BC Antes DAgger (Curvas Aleat.)",
        modelo_yolo=modelo_yolo,
        seeds=seeds_eval,
        max_steps=300,
        trafego=0.12,
        max_topdowns=1,
        max_cam_frames=2,
    )

    # 2) DAgger simplificado: coleta correcoes do perito nos estados de maior erro em curvas aleatorias
    xs_agg, ys_agg, erro_medio_rollout, erro_top_rollout = coletar_dagger_curvas(
        modelo, mapa="CSCC", steps_rollout=1000, fracao_top_erro=0.60, seed_base=400, trafego=0.12, beta=0.50, resolucao=(480, 288)
    )

    # Sem flip horizontal em vias com trafego (preserva mao direita e posicao real da faixa amarela central)
    # Agrega todos os estados retos com os estados criticos corrigidos pelo perito (peso 1x sem distorcer picos)
    rng_shuf = np.random.default_rng(42)
    x_comb = np.concatenate([x_reta, xs_agg], axis=0)
    y_comb = np.concatenate([y_reta, ys_agg], axis=0)
    perm = rng_shuf.permutation(len(x_comb))
    x_comb = x_comb[perm]
    y_comb = y_comb[perm]

    # Retreina por exatamente 5 epocas mantendo o otimizador aquecido e preservando os melhores pesos de validacao
    modelo.optimizer.learning_rate.assign(3e-4)
    cb_best = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True, verbose=0
    )
    hist_dagger = modelo.fit(
        x_comb,
        y_comb,
        epochs=5,
        batch_size=32,
        validation_split=0.15,
        shuffle=True,
        callbacks=[cb_best],
        verbose=0,
    )

    # 3) Avalia novamente nas mesmas 5 rotas procedurais com curvas e trafego apos DAgger
    reg_apos_dagger, _, td_apos, cam_apos = avaliar_bc_com_mae(
        modelo,
        "CSCC",
        "BC Apos DAgger (Curvas Aleat.)",
        modelo_yolo=modelo_yolo,
        seeds=seeds_eval,
        max_steps=300,
        trafego=0.12,
        max_topdowns=2,
        max_cam_frames=2,
    )

    df_comp = pd.DataFrame(reg_reta + reg_antes_dagger + reg_apos_dagger)
    caminho_csv = BASE_DIR / "tp3-3b_dagger_comparacao.csv"
    df_comp.to_csv(caminho_csv, index=False)

    caminho_td = BASE_DIR / "tp3-3b_layout_rotas_topdown.png"
    paineis_td_total = td_reta + td_antes + td_apos
    if paineis_td_total:
        criar_painel_opencv(paineis_td_total, caminho_td, largura=440, altura=440, colunas=2)

    caminho_cam = BASE_DIR / "tp3-3b_feed_camera_deteccoes.png"
    paineis_cam_total = cam_antes + cam_apos
    if paineis_cam_total:
        criar_painel_opencv(paineis_cam_total, caminho_cam, largura=460, altura=276, colunas=2)

    media_carros = float(df_comp["veiculos_trafego"].mean())
    print("=== TP3 - Exercicio 3B: Distribution Shift e DAgger Simplificado ===")
    print(f"Ambiente MetaDrive         : Reta (SSSSSS) -> Curvas Aleatorias (CSCC) | traffic_density=0.12 (~{media_carros:.1f} carros/ep)")
    print(f"Amostras pista reta        : {len(x_reta)} | Estados criticos agregados (DAgger): {len(xs_agg)} (total={len(x_comb)})")
    print(f"Erro rollout curvas (antes): MAE={erro_medio_rollout:.4f} (Top 60% criticos = {erro_top_rollout:.4f})\n")
    print(f"{'Cenario / Politica':<32} | {'Dist. Media (m)':>15} | {'Total Colisoes':>14} | {'Perm. Faixa (%)':>15} | {'MAE Steer':>10}")
    print("-" * 98)
    for nome_c in ("BC (Treino Reta -> Aval Reta)", "BC Antes DAgger (Curvas Aleat.)", "BC Apos DAgger (Curvas Aleat.)"):
        sub = df_comp[df_comp["politica"] == nome_c]
        print(
            f"{nome_c:<32} | {sub['distancia_m'].mean():>15.2f} | "
            f"{int(sub['colisoes'].sum()):>14d} | {sub['taxa_faixa_pct'].mean():>14.2f}% | {sub['mae_steer_vs_perito'].mean():>10.4f}"
        )

    # Grafico de evolucao do erro durante o retreino DAgger (5 epocas) + comparacao de MAE e distancia
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    ep_d = range(1, len(hist_dagger.history["loss"]) + 1)
    axes[0].plot(ep_d, hist_dagger.history["loss"], marker="o", lw=2.2, label="Treino MSE (DAgger)")
    axes[0].plot(ep_d, hist_dagger.history["val_loss"], marker="s", lw=2.2, label="Validacao MSE (DAgger)")
    axes[0].set_title("Retreino DAgger (5 Epocas)", fontweight="bold")
    axes[0].set_xlabel("Epoca de Retreino")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_xticks(list(ep_d))
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    nomes_bar = ["Reta\n(In-Dist)", "Curvas Aleat.\n(Antes DAgger)", "Curvas Aleat.\n(Apos DAgger)"]
    maes_bar = [
        df_comp[df_comp["politica"] == "BC (Treino Reta -> Aval Reta)"]["mae_steer_vs_perito"].mean(),
        df_comp[df_comp["politica"] == "BC Antes DAgger (Curvas Aleat.)"]["mae_steer_vs_perito"].mean(),
        df_comp[df_comp["politica"] == "BC Apos DAgger (Curvas Aleat.)"]["mae_steer_vs_perito"].mean(),
    ]
    dists_bar = [
        df_comp[df_comp["politica"] == "BC (Treino Reta -> Aval Reta)"]["distancia_m"].mean(),
        df_comp[df_comp["politica"] == "BC Antes DAgger (Curvas Aleat.)"]["distancia_m"].mean(),
        df_comp[df_comp["politica"] == "BC Apos DAgger (Curvas Aleat.)"]["distancia_m"].mean(),
    ]
    cores_bar = ["#0275D8", "#D9534F", "#2E8B57"]

    bars_m = axes[1].bar(nomes_bar, maes_bar, color=cores_bar, edgecolor="black")
    for b, v in zip(bars_m, maes_bar):
        axes[1].text(b.get_x() + b.get_width() / 2.0, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    axes[1].set_ylim(0, max(maes_bar) * 1.22)
    axes[1].set_title("Erro de Steering vs Perito (MAE)", fontweight="bold")
    axes[1].set_ylabel("MAE Steering (menor = melhor)")
    axes[1].grid(axis="y", alpha=0.3)

    bars_d = axes[2].bar(nomes_bar, dists_bar, color=cores_bar, edgecolor="black")
    for b, v in zip(bars_d, dists_bar):
        axes[2].text(b.get_x() + b.get_width() / 2.0, v + 3.0, f"{v:.1f} m", ha="center", va="bottom", fontweight="bold", fontsize=9)
    axes[2].set_ylim(0, max(dists_bar) * 1.20)
    axes[2].set_title("Distancia Media Percorrida (5 Eps)", fontweight="bold")
    axes[2].set_ylabel("Distancia Media (m)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("TP3-3B: Distribution Shift (Reta -> Rotas Aleatorias c/ Trafego) e DAgger", fontsize=13, fontweight="bold")
    fig.tight_layout()
    caminho_fig = BASE_DIR / "tp3-3b_dagger_evolucao.png"
    fig.savefig(caminho_fig, dpi=150, bbox_inches="tight")

    # Fragilidade do BC simples e motivacao para Aprendizado por Reforco (RL):
    # - Em BC supervisionado, assume-se dados i.i.d.; porem, em malha fechada, qualquer pequeno
    #   erro de predicao leva o veiculo a estados fora da distribuicao de treino (ex: curvas e trafego),
    #   onde o modelo nunca viu demonstracoes de recuperacao, causando erro composto quadratico O(T^2).
    # - O DAgger mitiga esse efeito consultando o perito online nos estados visitados pela propria
    #   politica, mas ainda depende de um oraculo perito disponivel e nao otimiza recompensas de
    #   longo prazo. Isso motiva o Aprendizado por Reforco (RL), onde o agente explora e aprende
    #   diretamente a partir da funcao de recompensa e penalidades de colisao/saida de pista.
    print(f"\nArquivos salvos: {caminho_fig.name}, {caminho_td.name}, {caminho_cam.name}, {caminho_csv.name}")

    if args.auto:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
