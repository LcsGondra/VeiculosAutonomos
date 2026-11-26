import argparse
import json
import math
import os
import time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from ex2a import carregar_traffic_scenes, construir_variante_cnn
from utils import BASE_DIR, resolver_dir_traffic_scenes


# Callback auxiliar para registrar o learning rate efetivo e preservar os melhores pesos de validacao
class RastreadorLREBest(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.lrs = []
        self.melhor_val_loss = float("inf")
        self.melhores_pesos = None

    def on_epoch_end(self, epoch, logs=None):
        lr_attr = self.model.optimizer.learning_rate
        if callable(lr_attr):
            step = int(self.model.optimizer.iterations.numpy())
            val = float(lr_attr(step).numpy())
        else:
            val = float(tf.keras.backend.get_value(lr_attr))
        self.lrs.append(val)
        vloss = float((logs or {}).get("val_loss", float("inf")))
        if vloss < self.melhor_val_loss:
            self.melhor_val_loss = vloss
            self.melhores_pesos = self.model.get_weights()


def carregar_melhor_variante_2a():
    caminho = BASE_DIR / "tp3-2a_melhor_variante.json"
    if caminho.exists():
        return json.loads(caminho.read_text(encoding="utf-8"))
    return {"variante": "4. Dropout + BatchNorm", "usar_dropout": True, "usar_bn": True}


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
    epocas = int(args.epochs)
    batch_size = 16
    steps_por_epoca = max(1, math.ceil(len(x_tr) / batch_size))

    cfg_melhor = carregar_melhor_variante_2a()
    usar_do = bool(cfg_melhor["usar_dropout"])
    usar_bn = bool(cfg_melhor["usar_bn"])

    estrategias = ["Decaimento Exponencial", "ReduceLROnPlateau", "Cosine Annealing (Restarts)"]
    registros = []
    curvas = {}

    for nome in estrategias:
        keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        modelo = construir_variante_cnn(
            usar_dropout=usar_do,
            usar_bn=usar_bn,
            input_shape=x_tr.shape[1:],
        )
        rastreador = RastreadorLREBest()
        callbacks = [rastreador]

        if nome == "Decaimento Exponencial":
            opt = keras.optimizers.Adam(learning_rate=1e-3)
            # Reducao exponencial suave: lr(t) = 1e-3 * exp(-0.08 * epoca)
            callbacks.append(
                keras.callbacks.LearningRateScheduler(
                    lambda epoch, lr: 1e-3 * math.exp(-0.08 * epoch), verbose=0
                )
            )
        elif nome == "ReduceLROnPlateau":
            opt = keras.optimizers.Adam(learning_rate=1e-3)
            callbacks.append(
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=0
                )
            )
        else:
            # CosineDecayRestarts reinicia o cosseno a cada ciclo, criando warm restarts
            schedule = keras.optimizers.schedules.CosineDecayRestarts(
                initial_learning_rate=1e-3,
                first_decay_steps=steps_por_epoca * 8,
                t_mul=1.5,
                m_mul=0.85,
                alpha=0.05,
            )
            opt = keras.optimizers.Adam(learning_rate=schedule)

        modelo.compile(
            optimizer=opt,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        t0 = time.perf_counter()
        hist = modelo.fit(
            x_tr,
            y_tr,
            validation_data=(x_va, y_va),
            epochs=epocas,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0,
        )
        tempo_s = time.perf_counter() - t0
        if rastreador.melhores_pesos is not None:
            modelo.set_weights(rastreador.melhores_pesos)
        _, test_acc = modelo.evaluate(x_te, y_te, verbose=0)

        curvas[nome] = {
            "lr": rastreador.lrs,
            "val_loss": hist.history["val_loss"],
        }
        registros.append(
            {
                "estrategia": nome,
                "tempo_treino_s": round(tempo_s, 3),
                "test_acc_pct": round(float(test_acc) * 100.0, 2),
                "pico_val_acc_pct": round(float(max(hist.history["val_accuracy"])) * 100.0, 2),
                "min_val_loss": round(float(min(hist.history["val_loss"])), 4),
            }
        )

    print("=== TP3 - Exercicio 2B: Comparacao de Learning Rate Scheduling ===")
    print(f"Variante base (melhor do Ex 2A): {cfg_melhor['variante']} (Dropout={usar_do}, BatchNorm={usar_bn})\n")
    print(f"{'Estrategia':<29} | {'Tempo (s)':>10} | {'Pico Val Acc':>12} | {'Teste Acc':>10} | {'Min Val Loss':>12}")
    print("-" * 85)
    for r in registros:
        print(
            f"{r['estrategia']:<29} | {r['tempo_treino_s']:>10.2f} | {r['pico_val_acc_pct']:>11.2f}% | "
            f"{r['test_acc_pct']:>9.2f}% | {r['min_val_loss']:>12.4f}"
        )

    caminho_csv = BASE_DIR / "tp3-2b_resultados.csv"
    pd.DataFrame(registros).to_csv(caminho_csv, index=False)

    cores = {
        "Decaimento Exponencial": "#0275D8",
        "ReduceLROnPlateau": "#F0AD4E",
        "Cosine Annealing (Restarts)": "#2E8B57",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for nome in estrategias:
        ep_x = range(1, len(curvas[nome]["lr"]) + 1)
        axes[0].plot(ep_x, curvas[nome]["lr"], label=nome, color=cores[nome], lw=2.2)
        axes[1].plot(ep_x, curvas[nome]["val_loss"], label=nome, color=cores[nome], lw=2.2)

    axes[0].set_title("Curva de Learning Rate por Epoca", fontweight="bold")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Learning Rate")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].set_title("Validation Loss por Epoca", fontweight="bold")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Validation Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper right")

    fig.suptitle(
        f"TP3-2B: Learning Rate Scheduling sobre {cfg_melhor['variante']}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    caminho_fig = BASE_DIR / "tp3-2b_lr_schedules.png"
    fig.savefig(caminho_fig, dpi=150, bbox_inches="tight")

    # Efeito dos warm restarts no Cosine Annealing:
    # - Ao reiniciar periodicamente o learning rate para um pico alto (warm restart) e depois
    #   decai-lo suavemente segundo uma curva cosseno, o otimizador recebe energia cinetica
    #   suficiente para escapar de minimos locais rasos ou regioes de sela onde ficou estagnado,
    #   explorando bacias de perda mais largas e planas (associadas a melhor generalizacao).
    print(f"\nArquivos salvos: {caminho_fig.name}, {caminho_csv.name}")

    if args.auto:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
