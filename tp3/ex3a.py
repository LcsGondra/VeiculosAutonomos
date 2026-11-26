import argparse
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.examples import expert
from utils import BASE_DIR, criar_painel_opencv, preprocessar_dave2


# Configura MetaDrive com rotas procedurais aleatorias (map=int), trafego ativo e RGBCamera 160x96
def criar_ambiente_bc(mapa=4, render=False, horizonte=400, semente=0, trafego=0.22):
    config = {
        "use_render": bool(render),
        "image_observation": True,
        "window_size": (160, 96),
        "norm_pixel": False,
        "stack_size": 1,
        "sensors": {"rgb_camera": (RGBCamera, 160, 96)},
        "vehicle_config": {"image_source": "rgb_camera"},
        "map": mapa,
        "traffic_density": float(trafego),
        "horizon": int(horizonte),
        "num_scenarios": 2000,
        "start_seed": int(semente),
        "log_level": 50,
        "out_of_road_done": True,
        "crash_vehicle_done": False,
        "crash_object_done": False,
    }
    return MetaDriveEnv(config)


# Extrai frame BGR uint8 da observacao do MetaDrive (Panda3D ja entrega canais em ordem BGR)
def extrair_frame_bgr(obs):
    img = np.asarray(obs["image"])
    if img.ndim == 4:
        img = img[..., -1]
    img = img[..., :3]
    if np.issubdtype(img.dtype, np.floating):
        escala = 255.0 if float(np.max(img)) <= 1.01 else 1.0
        img = np.clip(img * escala, 0, 255).astype(np.uint8)
    else:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img.copy()


# Renderiza o layout da rota visto de cima (BEV/top-down) com trafego e trajetoria do ego
def capturar_layout_topdown(env, tamanho=(520, 520), scaling=2.2):
    td_rgb = env.render(
        mode="top_down",
        window=False,
        screen_size=tamanho,
        scaling=scaling,
        draw_target_vehicle_trajectory=True,
    )
    return cv2.cvtColor(np.asarray(td_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)


# Consulta o agente perito PPO do MetaDrive
def acao_perito(veiculo):
    acao = np.asarray(expert(veiculo, deterministic=True), dtype=np.float32).reshape(-1)
    return np.clip(acao[:2], -1.0, 1.0)


# Inferencia direta em modo avaliacao (evita overhead do loop de dataset do model.predict para batch=1)
def prever_acao_rapida(modelo_bc, frame_bgr):
    inp = preprocessar_dave2(frame_bgr, largura=160, altura=66)[None, ...]
    pred = modelo_bc(inp, training=False).numpy()[0]
    return np.clip(pred, -1.0, 1.0).astype(np.float32)


# Arquitetura CNN de regressao (baseada no Ex 1B: >=3 blocos Conv+BN+MaxPool, Dense+Dropout 0.3/0.5)
def construir_cnn_bc(input_shape=(66, 160, 3), lr=1e-3):
    modelo = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(24, (5, 5), strides=(2, 2), padding="same", activation="relu"),
            layers.BatchNormalization(momentum=0.9),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(36, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(momentum=0.9),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(48, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(momentum=0.9),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(momentum=0.9),
            layers.Flatten(),
            layers.Dense(100, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(50, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(2, activation="linear"),
        ],
        name="bc_dave2_metadrive",
    )
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"],
    )
    return modelo


# Coleta pares (frame_preprocessado, acao_perito) em rotas aleatorias com trafego ativo
def coletar_demonstracoes(mapa=4, total_steps=2000, horizonte=400, seed_base=10, trafego=0.22, retornar_grupos=False):
    env = criar_ambiente_bc(mapa=mapa, horizonte=horizonte, semente=0, trafego=trafego)
    xs, ys, grupos = [], [], []
    ep = 0
    try:
        obs, _ = env.reset(seed=seed_base + ep)
        for _ in range(total_steps):
            frame_bgr = extrair_frame_bgr(obs)
            act = acao_perito(env.agent)
            xs.append(preprocessar_dave2(frame_bgr, largura=160, altura=66))
            ys.append(act)
            grupos.append(ep)
            obs, _, done, trunc, _ = env.step(act)
            if done or trunc:
                ep += 1
                obs, _ = env.reset(seed=seed_base + ep)
    finally:
        env.close()
    x_arr = np.asarray(xs, dtype=np.float32)
    y_arr = np.asarray(ys, dtype=np.float32)
    if retornar_grupos:
        return x_arr, y_arr, np.asarray(grupos, dtype=np.int32)
    return x_arr, y_arr


# Split por episodio inteiro evitando vazamento temporal entre treino e validacao
def dividir_por_episodio(xs, ys, grupos, frac_val=0.20, seed=42):
    eps = np.unique(grupos)
    rng = np.random.default_rng(seed)
    rng.shuffle(eps)
    n_val = max(1, int(np.ceil(len(eps) * frac_val)))
    mask_val = np.isin(grupos, eps[:n_val])
    if mask_val.all() or (~mask_val).sum() == 0:
        corte = max(1, int(0.8 * len(xs)))
        mask_val = np.zeros(len(xs), dtype=bool)
        mask_val[corte:] = True
    return xs[~mask_val], ys[~mask_val], xs[mask_val], ys[mask_val]


# Avalia politica em 5 episodios (rotas aleatorias com trafego) e captura feed + layout visto de cima
def avaliar_politica(
    env,
    tipo_politica,
    modelo_bc=None,
    seeds=(101, 102, 103, 104, 105),
    max_steps=350,
    gravar_video=False,
    caminho_video=None,
    capturar_topdown=False,
):
    rng = np.random.default_rng(77)
    registros = []
    melhor_frames_ep = []
    melhor_dist_ep = -1.0
    paineis_topdown = []
    writer = None
    if gravar_video and caminho_video is not None:
        writer = cv2.VideoWriter(str(caminho_video), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 192))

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
            frames_deste_ep = []

            for st in range(max_steps):
                frame_bgr = extrair_frame_bgr(obs)
                if tipo_politica == "Aleatoria":
                    act = np.array([float(rng.uniform(-0.6, 0.6)), float(rng.uniform(0.2, 0.8))], dtype=np.float32)
                elif tipo_politica == "Perito (PPO)":
                    act = acao_perito(env.agent)
                else:
                    act = prever_acao_rapida(modelo_bc, frame_bgr)

                obs, _, done, trunc, info = env.step(act)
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

                if tipo_politica == "Behavioral Cloning (CNN)":
                    vis_raw = cv2.resize(frame_bgr, (320, 192), interpolation=cv2.INTER_NEAREST)
                    frames_deste_ep.append((st + 1, float(act[0]), float(act[1]), vis_raw))
                    if writer is not None and ep_idx == 1:
                        vis_vid = vis_raw.copy()
                        cv2.rectangle(vis_vid, (0, 0), (320, 28), (18, 24, 34), -1)
                        cv2.putText(
                            vis_vid,
                            f"BC Ep1 St={st+1:03d} | steer={act[0]:+.2f} thr={act[1]:+.2f}",
                            (8, 19),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )
                        writer.write(vis_vid)

                if done or trunc:
                    break

            if capturar_topdown and len(paineis_topdown) < 4:
                td_img = capturar_layout_topdown(env, tamanho=(480, 480), scaling=2.0)
                paineis_topdown.append(
                    (f"Ep {ep_idx} (seed={seed} | {qtd_veiculos} carros | {dist_total:.1f}m)", td_img)
                )

            if tipo_politica == "Behavioral Cloning (CNN)" and dist_total > melhor_dist_ep and len(frames_deste_ep) >= 4:
                melhor_dist_ep = dist_total
                melhor_frames_ep = frames_deste_ep

            taxa_faixa = (steps_na_faixa / max(steps_ep, 1)) * 100.0
            registros.append(
                {
                    "politica": tipo_politica,
                    "episodio": ep_idx,
                    "seed": int(seed),
                    "veiculos_trafego": int(qtd_veiculos),
                    "steps": steps_ep,
                    "distancia_m": round(dist_total, 2),
                    "colisoes": int(colisoes),
                    "taxa_faixa_pct": round(taxa_faixa, 2),
                }
            )
    finally:
        if writer is not None:
            writer.release()

    amostras_frames = []
    if len(melhor_frames_ep) >= 4:
        indices = np.linspace(0, len(melhor_frames_ep) - 1, 4, dtype=int)
        for idx_f in indices:
            st_num, st_ang, st_thr, img_f = melhor_frames_ep[int(idx_f)]
            amostras_frames.append((f"Step {st_num} | steer={st_ang:+.2f} thr={st_thr:+.2f}", img_f))

    return registros, amostras_frames, paineis_topdown


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--steps_coleta", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=22)
    args = parser.parse_args()

    if args.auto:
        matplotlib.use("Agg")

    tf.keras.utils.set_random_seed(42)

    # Coleta em rotas procedurais aleatorias (map=4 blocos por seed) com trafego ativo (density=0.22)
    x_demo, y_demo, grupos = coletar_demonstracoes(
        mapa=4,
        total_steps=int(args.steps_coleta),
        horizonte=400,
        seed_base=10,
        trafego=0.22,
        retornar_grupos=True,
    )
    x_tr, y_tr, x_va, y_va = dividir_por_episodio(x_demo, y_demo, grupos, frac_val=0.20, seed=42)

    # Data augmentation por espelhamento horizontal no treino (inverte sinal do steering)
    x_tr_flip = x_tr[:, :, ::-1, :]
    y_tr_flip = y_tr.copy()
    y_tr_flip[:, 0] *= -1.0
    x_tr_aug = np.concatenate([x_tr, x_tr_flip], axis=0)
    y_tr_aug = np.concatenate([y_tr, y_tr_flip], axis=0)

    modelo = construir_cnn_bc(input_shape=x_tr.shape[1:], lr=1e-3)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=0),
    ]
    hist = modelo.fit(
        x_tr_aug,
        y_tr_aug,
        validation_data=(x_va, y_va),
        epochs=int(args.epochs),
        batch_size=32,
        shuffle=True,
        callbacks=callbacks,
        verbose=0,
    )

    caminho_modelo = BASE_DIR / "tp3-3a_bc_model.keras"
    modelo.save(caminho_modelo)
    modelo_carregado = keras.models.load_model(caminho_modelo)

    seeds_eval = (101, 102, 103, 104, 105)
    caminho_mp4 = BASE_DIR / "tp3-3a_rollout_bc.mp4"
    env_eval = criar_ambiente_bc(mapa=4, horizonte=350, semente=0, trafego=0.22)
    try:
        reg_rand, _, _ = avaliar_politica(env_eval, "Aleatoria", seeds=seeds_eval, max_steps=350)
        reg_bc, frames_bc, topdowns_bc = avaliar_politica(
            env_eval,
            "Behavioral Cloning (CNN)",
            modelo_bc=modelo_carregado,
            seeds=seeds_eval,
            max_steps=350,
            gravar_video=True,
            caminho_video=caminho_mp4,
            capturar_topdown=True,
        )
        reg_exp, _, _ = avaliar_politica(env_eval, "Perito (PPO)", seeds=seeds_eval, max_steps=350)
    finally:
        env_eval.close()

    todos_reg = reg_rand + reg_bc + reg_exp
    df_reg = pd.DataFrame(todos_reg)
    caminho_csv = BASE_DIR / "tp3-3a_comparacao_5_episodios.csv"
    df_reg.to_csv(caminho_csv, index=False)

    caminho_feed = BASE_DIR / "tp3-3a_feed_bc.png"
    if frames_bc:
        criar_painel_opencv(frames_bc, caminho_feed, largura=360, altura=216, colunas=2)

    caminho_topdown = BASE_DIR / "tp3-3a_layout_rotas_topdown.png"
    if topdowns_bc:
        criar_painel_opencv(topdowns_bc, caminho_topdown, largura=440, altura=440, colunas=2)

    media_veic = float(df_reg[df_reg["politica"] == "Behavioral Cloning (CNN)"]["veiculos_trafego"].mean())
    print("=== TP3 - Exercicio 3A: Behavioral Cloning no MetaDrive ===")
    print(f"Ambiente MetaDrive     : Rotas procedurais aleatorias (map=4) | traffic_density=0.22 (~{media_veic:.1f} carros/ep)")
    print(f"Dataset coletado       : {len(x_demo)} pares originais ({len(x_tr_aug)} treino c/ flip) | Epocas={len(hist.history['loss'])}")
    print(f"Melhor Val Loss (MSE)  : {min(hist.history['val_loss']):.5f}\n")
    print(f"{'Politica':<26} | {'Dist. Media (m)':>15} | {'Total Colisoes':>14} | {'Perm. Faixa (%)':>15}")
    print("-" * 80)
    for pol in ("Aleatoria", "Behavioral Cloning (CNN)", "Perito (PPO)"):
        sub = df_reg[df_reg["politica"] == pol]
        print(
            f"{pol:<26} | {sub['distancia_m'].mean():>15.2f} | "
            f"{int(sub['colisoes'].sum()):>14d} | {sub['taxa_faixa_pct'].mean():>14.2f}%"
        )

    print(f"\nArquivos salvos: {caminho_csv.name}, {caminho_feed.name}, {caminho_topdown.name}, {caminho_mp4.name}")


if __name__ == "__main__":
    main()
