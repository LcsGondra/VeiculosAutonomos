import argparse
import json
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from utils import BASE_DIR, resolver_dir_traffic_scenes


CLASSES_TRAFFIC = ["highway", "intersection", "parking", "school_zone", "construction"]


# Carrega imagens de train/val/test do dataset traffic_scenes normalizadas em [0, 1]
def carregar_traffic_scenes(dir_base, tamanho=(128, 96), aumentar_treino=True, seed=42):
    rng = np.random.default_rng(seed)

    def ler_split(nome_split, aplicar_aug=False):
        xs, ys = [], []
        for cls_idx, cls_nome in enumerate(CLASSES_TRAFFIC):
            pasta = dir_base / nome_split / cls_nome
            for arq in sorted(pasta.iterdir()):
                if arq.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                img = cv2.imread(str(arq))
                if img is None:
                    continue
                img_rgb = cv2.cvtColor(cv2.resize(img, tamanho, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                xs.append(img_rgb.astype(np.float32) / 255.0)
                ys.append(cls_idx)
                if aplicar_aug:
                    # Flip horizontal e variacao de brilho ampliam a diversidade do conjunto de treino
                    flip = cv2.flip(img_rgb, 1)
                    xs.append(flip.astype(np.float32) / 255.0)
                    ys.append(cls_idx)
                    fator = float(rng.uniform(0.80, 1.20))
                    brilho = np.clip(img_rgb.astype(np.float32) * fator / 255.0, 0.0, 1.0)
                    xs.append(brilho.astype(np.float32))
                    ys.append(cls_idx)
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32)

    x_tr, y_tr = ler_split("train", aplicar_aug=aumentar_treino)
    x_va, y_va = ler_split("val", aplicar_aug=False)
    x_te, y_te = ler_split("test", aplicar_aug=False)
    return (x_tr, y_tr), (x_va, y_va), (x_te, y_te)


# Constroi a mesma arquitetura-base (16/32/48 + Dense 64) variando apenas Dropout(0.5) e BatchNormalization
def construir_variante_cnn(usar_dropout=False, usar_bn=False, input_shape=(96, 128, 3), num_classes=5, lr=1e-3):
    camadas = [layers.Input(shape=input_shape)]
    for filtros in (16, 32, 48):
        camadas.append(layers.Conv2D(filtros, (3, 3), padding="same", use_bias=not usar_bn))
        if usar_bn:
            camadas.append(layers.BatchNormalization(momentum=0.9))
        camadas.append(layers.Activation("relu"))
        camadas.append(layers.MaxPooling2D((2, 2)))

    camadas.append(layers.GlobalAveragePooling2D())
    camadas.append(layers.Dense(64, activation="relu"))
    if usar_dropout:
        camadas.append(layers.Dropout(0.5))
    camadas.append(layers.Dense(num_classes, activation="softmax"))

    modelo = keras.Sequential(camadas)
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    if args.auto:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dir_ds = resolver_dir_traffic_scenes()
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = carregar_traffic_scenes(dir_ds)

    variantes = [
        ("1. Baseline (sem reg.)", False, False, "#D9534F"),
        ("2. Dropout (0.5)", True, False, "#F0AD4E"),
        ("3. BatchNormalization", False, True, "#0275D8"),
        ("4. Dropout + BatchNorm", True, True, "#2E8B57"),
    ]

    resultados = []
    historicos = {}

    for nome, use_do, use_bn, cor in variantes:
        keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        modelo = construir_variante_cnn(usar_dropout=use_do, usar_bn=use_bn, input_shape=x_tr.shape[1:])
        early = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, min_delta=1e-4, restore_best_weights=True, verbose=0
        )
        hist = modelo.fit(
            x_tr,
            y_tr,
            validation_data=(x_va, y_va),
            epochs=int(args.epochs),
            batch_size=16,
            callbacks=[early],
            verbose=0,
        )
        val_acc_hist = hist.history["val_accuracy"]
        tr_acc_hist = hist.history["accuracy"]
        val_loss_hist = hist.history["val_loss"]

        ep_best = int(np.argmin(val_loss_hist)) + 1
        pico_val_acc = float(max(val_acc_hist))
        gap_tv = float(tr_acc_hist[ep_best - 1] - val_acc_hist[ep_best - 1])
        _, test_acc = modelo.evaluate(x_te, y_te, verbose=0)

        historicos[nome] = (val_loss_hist, cor)
        resultados.append(
            {
                "variante": nome,
                "usar_dropout": use_do,
                "usar_bn": use_bn,
                "pico_val_acc": round(pico_val_acc * 100.0, 2),
                "test_acc": round(float(test_acc) * 100.0, 2),
                "epoca_convergencia": ep_best,
                "epocas_totais": len(val_loss_hist),
                "gap_treino_val_pp": round(gap_tv * 100.0, 2),
                "min_val_loss": round(float(min(val_loss_hist)), 4),
            }
        )

    # Seleciona a melhor variante exclusivamente por validacao (menor val_loss, desempate por pico val_acc)
    ranking = sorted(resultados, key=lambda r: (r["min_val_loss"], -r["pico_val_acc"]))
    melhor = ranking[0]
    caminho_melhor = BASE_DIR / "tp3-2a_melhor_variante.json"
    caminho_melhor.write_text(
        json.dumps(
            {
                "variante": melhor["variante"],
                "usar_dropout": melhor["usar_dropout"],
                "usar_bn": melhor["usar_bn"],
                "min_val_loss": melhor["min_val_loss"],
                "pico_val_acc": melhor["pico_val_acc"],
                "test_acc": melhor["test_acc"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=== TP3 - Exercicio 2A: Ablacao Controlada de Regularizacao (5 Cenas de Trafego) ===")
    print(f"Dataset traffic_scenes : Treino={len(x_tr)} (c/ aug) | Val={len(x_va)} | Teste={len(x_te)}\n")
    print(f"{'Variante':<26} | {'Pico Val Acc':>12} | {'Teste Acc':>10} | {'Epoca Conv.':>11} | {'Gap T-V (pp)':>12} | {'Min Val Loss':>12}")
    print("-" * 96)
    for r in resultados:
        print(
            f"{r['variante']:<26} | {r['pico_val_acc']:>11.2f}% | {r['test_acc']:>9.2f}% | "
            f"{r['epoca_convergencia']:>11d} | {r['gap_treino_val_pp']:>+11.2f} | {r['min_val_loss']:>12.4f}"
        )
    print(f"\nMelhor variante (criterio validacao): {melhor['variante']} (Min Val Loss={melhor['min_val_loss']:.4f}, Teste={melhor['test_acc']:.2f}%)")

    caminho_csv = BASE_DIR / "tp3-2a_ablacao.csv"
    pd.DataFrame(resultados).drop(columns=["usar_dropout", "usar_bn"]).to_csv(caminho_csv, index=False)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for nome, (vloss, cor) in historicos.items():
        ax.plot(range(1, len(vloss) + 1), vloss, label=nome, color=cor, lw=2.2, marker="o", markersize=3.5)
    ax.set_title("TP3-2A: Ablacao de Regularizacao — Curvas de Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoca")
    ax.set_ylabel("Validation Loss (Cross-Entropy)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    caminho_fig = BASE_DIR / "tp3-2a_comparacao_val_loss.png"
    fig.savefig(caminho_fig, dpi=150, bbox_inches="tight")

    # Analise de generalizacao:
    # - A escolha da melhor variante segue estritamente o conjunto de validacao (menor val_loss e
    #   maior pico de val_accuracy), evitando vazamento do conjunto de teste na decisao de arquitetura.
    # - BatchNormalization estabiliza a distribuicao das ativacoes convolucionais (reduzindo a perda
    #   minima de validacao), enquanto Dropout(0.5) na camada densa penaliza co-adaptacao de neuronios
    #   para conter overfitting em datasets compactos; o JSON salvo repassa automaticamente a variante
    #   vencedora para o estudo de Learning Rate Scheduling em ex2b.py.
    print(f"\nArquivos salvos: {caminho_fig.name}, {caminho_csv.name}, {caminho_melhor.name}")

    if args.auto:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
