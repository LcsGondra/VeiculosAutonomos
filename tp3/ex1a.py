import argparse
from pathlib import Path
import cv2
import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from utils import BASE_DIR, criar_painel_opencv, resolver_dir_udacity


# Discretiza angulos de steering em bins e agrupa caudas raras para estratificacao segura
def criar_bins_estratificados(steerings, num_bins=21):
    bordas = np.linspace(-1.05, 1.05, num_bins + 1)
    bins = np.digitize(steerings, bordas) - 1
    valores, contagens = np.unique(bins, return_counts=True)
    # Bins com menos de 4 amostras sao fundidos ao vizinho mais proximo para evitar erro no split
    mapa = {}
    bins_validos = valores[contagens >= 4]
    for v in valores:
        if v in bins_validos:
            mapa[v] = int(v)
        else:
            mais_proximo = int(bins_validos[np.argmin(np.abs(bins_validos - v))])
            mapa[v] = mais_proximo
    return np.array([mapa[int(b)] for b in bins], dtype=np.int32)


# Aplica split estratificado 70% treino / 15% validacao / 15% teste
def dividir_dataset_70_15_15(df, seed=42):
    bins = criar_bins_estratificados(df["steering"].to_numpy(dtype=np.float32))
    df_proc = df.copy()
    df_proc["bin_strat"] = bins

    df_treino, df_temp = train_test_split(
        df_proc,
        test_size=0.30,
        random_state=seed,
        stratify=df_proc["bin_strat"],
    )
    bins_temp = criar_bins_estratificados(df_temp["steering"].to_numpy(dtype=np.float32), num_bins=15)
    df_val, df_teste = train_test_split(
        df_temp,
        test_size=0.50,
        random_state=seed,
        stratify=bins_temp,
    )
    return df_treino.reset_index(drop=True), df_val.reset_index(drop=True), df_teste.reset_index(drop=True)


# Limita o excesso de amostras com steering proximo de zero no conjunto de treino
def balancear_treino(df_treino, num_bins=21, max_por_bin=95, seed=42):
    rng = np.random.default_rng(seed)
    bordas = np.linspace(-1.05, 1.05, num_bins + 1)
    bins = np.digitize(df_treino["steering"].to_numpy(dtype=np.float32), bordas)
    indices_mantidos = []
    for b in np.unique(bins):
        idx_bin = np.where(bins == b)[0]
        if len(idx_bin) > max_por_bin:
            idx_bin = rng.choice(idx_bin, size=max_por_bin, replace=False)
        indices_mantidos.extend(idx_bin.tolist())
    indices_mantidos.sort()
    return df_treino.iloc[indices_mantidos].reset_index(drop=True)


# Flip horizontal da imagem com inversao exata do sinal do angulo de steering
def aug_flip_horizontal(img_bgr, steering):
    return cv2.flip(img_bgr, 1), -float(steering)


# Variacao aleatoria de brilho no canal V do espaco HSV
def aug_brilho_aleatorio(img_bgr, rng):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    fator = float(rng.uniform(0.50, 1.45))
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * fator, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


# Sombra sintetica diagonal simulando oclusao parcial por arvores ou edificios
def aug_sombra_sintetica(img_bgr, rng):
    h, w = img_bgr.shape[:2]
    x1 = int(rng.integers(0, w))
    x2 = int(rng.integers(0, w))
    lado_esquerdo = bool(rng.integers(0, 2))
    if lado_esquerdo:
        pts = np.array([[0, 0], [x1, 0], [x2, h], [0, h]], dtype=np.int32)
    else:
        pts = np.array([[x1, 0], [w, 0], [w, h], [x2, h]], dtype=np.int32)
    mascara = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mascara, [pts], 255)
    hls = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HLS).astype(np.float32)
    atenuacao = float(rng.uniform(0.35, 0.65))
    hls[:, :, 1][mascara > 0] *= atenuacao
    return cv2.cvtColor(np.clip(hls, 0, 255).astype(np.uint8), cv2.COLOR_HLS2BGR)


# Recorte aleatorio da regiao inferior (capo/pista proxima) com reamostragem ao tamanho original
def aug_recorte_inferior(img_bgr, rng):
    h, w = img_bgr.shape[:2]
    corte_inf = int(rng.uniform(0.08, 0.22) * h)
    desloc_x = int(rng.uniform(-0.04, 0.04) * w)
    x_ini = max(0, desloc_x)
    x_fim = min(w, w + desloc_x) if desloc_x < 0 else w
    recorte = img_bgr[0 : h - corte_inf, x_ini:x_fim]
    return cv2.resize(recorte, (w, h), interpolation=cv2.INTER_AREA)


# Pipeline combinado de data augmentation para direcao autonoma
def aplicar_augmentation_completo(img_bgr, steering, rng):
    img = img_bgr.copy()
    ang = float(steering)
    if rng.random() < 0.50:
        img, ang = aug_flip_horizontal(img, ang)
    if rng.random() < 0.80:
        img = aug_brilho_aleatorio(img, rng)
    if rng.random() < 0.60:
        img = aug_sombra_sintetica(img, rng)
    if rng.random() < 0.65:
        img = aug_recorte_inferior(img, rng)
    return img, ang


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto", action="store_true")
    args = parser.parse_args()

    if args.auto:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dir_udacity = resolver_dir_udacity()
    df = pd.read_csv(dir_udacity / "driving_log.csv")
    df["center_clean"] = df["center"].astype(str).str.strip()

    df_treino, df_val, df_teste = dividir_dataset_70_15_15(df, seed=42)
    df_treino_bal = balancear_treino(df_treino, num_bins=21, max_por_bin=95, seed=42)

    total = len(df)
    print("=== TP3 - Exercicio 1A: Preparacao, Balanceamento e Augmentation do Dataset ===")
    print(f"Dataset Udacity carregado : {total} amostras")
    print(
        f"Split Estratificado       : Treino={len(df_treino)} ({len(df_treino)/total*100:.2f}%) | "
        f"Val={len(df_val)} ({len(df_val)/total*100:.2f}%) | "
        f"Teste={len(df_teste)} ({len(df_teste)/total*100:.2f}%)"
    )
    print(
        f"Balanceamento do Treino   : {len(df_treino)} -> {len(df_treino_bal)} amostras "
        f"(reducao de {(1 - len(df_treino_bal)/len(df_treino))*100:.1f}% do vies central)"
    )

    # Salva resumo dos splits em CSV para auditoria
    resumo_splits = pd.DataFrame(
        [
            {"split": "treino_bruto", "amostras": len(df_treino), "proporcao_pct": round(len(df_treino) / total * 100, 2), "media_steering": round(float(df_treino["steering"].mean()), 5), "dp_steering": round(float(df_treino["steering"].std()), 5)},
            {"split": "treino_balanceado", "amostras": len(df_treino_bal), "proporcao_pct": round(len(df_treino_bal) / total * 100, 2), "media_steering": round(float(df_treino_bal["steering"].mean()), 5), "dp_steering": round(float(df_treino_bal["steering"].std()), 5)},
            {"split": "validacao", "amostras": len(df_val), "proporcao_pct": round(len(df_val) / total * 100, 2), "media_steering": round(float(df_val["steering"].mean()), 5), "dp_steering": round(float(df_val["steering"].std()), 5)},
            {"split": "teste", "amostras": len(df_teste), "proporcao_pct": round(len(df_teste) / total * 100, 2), "media_steering": round(float(df_teste["steering"].mean()), 5), "dp_steering": round(float(df_teste["steering"].std()), 5)},
        ]
    )
    caminho_csv = BASE_DIR / "tp3-1a_splits.csv"
    resumo_splits.to_csv(caminho_csv, index=False)

    # Imprime histograma textual de distribuicao antes e apos balanceamento
    bordas_print = np.linspace(-1.0, 1.0, 10)
    hist_antes, _ = np.histogram(df_treino["steering"], bins=bordas_print)
    hist_depois, _ = np.histogram(df_treino_bal["steering"], bins=bordas_print)
    print("\n--- Histograma de Steering (Treino Antes vs Apos Balanceamento) ---")
    print(f"{'Faixa Steering':<22} | {'Antes':>8} | {'Apos Bal.':>10}")
    print("-" * 46)
    for i in range(len(hist_antes)):
        faixa = f"[{bordas_print[i]:+.2f}, {bordas_print[i+1]:+.2f})"
        print(f"{faixa:<22} | {int(hist_antes[i]):>8} | {int(hist_depois[i]):>10}")

    # Plot do histograma antes vs depois do balanceamento
    fig_h, axes_h = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
    axes_h[0].hist(df_treino["steering"], bins=21, color="#D9534F", edgecolor="black", alpha=0.85)
    axes_h[0].set_title(f"Antes do Balanceamento (N={len(df_treino)})", fontweight="bold")
    axes_h[0].set_xlabel("Angulo de Steering (normalizado)")
    axes_h[0].set_ylabel("Frequencia")
    axes_h[0].grid(alpha=0.3)

    axes_h[1].hist(df_treino_bal["steering"], bins=21, color="#2E8B57", edgecolor="black", alpha=0.85)
    axes_h[1].set_title(f"Apos Balanceamento (N={len(df_treino_bal)})", fontweight="bold")
    axes_h[1].set_xlabel("Angulo de Steering (normalizado)")
    axes_h[1].set_ylabel("Frequencia")
    axes_h[1].grid(alpha=0.3)

    fig_h.suptitle("TP3-1A: Distribuicao de Steering Antes e Apos Balanceamento", fontsize=13, fontweight="bold")
    fig_h.tight_layout()
    caminho_hist = BASE_DIR / "tp3-1a_histograma_balanceamento.png"
    fig_h.savefig(caminho_hist, dpi=150, bbox_inches="tight")

    # Gera grid 4x6 alinhado: 4 linhas (transformacoes) x 6 colunas (amostras distintas)
    rng = np.random.default_rng(123)
    amostras_base = df_treino_bal.sample(n=6, random_state=7).reset_index(drop=True)
    linha_orig, linha_flip, linha_somb, linha_full = [], [], [], []
    for idx_col in range(len(amostras_base)):
        row = amostras_base.iloc[idx_col]
        img_orig = cv2.imread(str(dir_udacity / row["center_clean"]))
        ang_orig = float(row["steering"])
        linha_orig.append((f"Orig #{idx_col+1} | y={ang_orig:+.3f}", img_orig))

        img_flip, ang_flip = aug_flip_horizontal(img_orig, ang_orig)
        linha_flip.append((f"Flip #{idx_col+1} | y={ang_flip:+.3f}", img_flip))

        img_somb = aug_sombra_sintetica(aug_brilho_aleatorio(img_orig, rng), rng)
        linha_somb.append((f"Brilho+Sombra #{idx_col+1}", img_somb))

        img_comp, ang_comp = aplicar_augmentation_completo(img_orig, ang_orig, rng)
        linha_full.append((f"Crop+Full #{idx_col+1} | y={ang_comp:+.3f}", img_comp))

    pares_grid = linha_orig + linha_flip + linha_somb + linha_full
    caminho_grid = BASE_DIR / "tp3-1a_grid_4x6_augmentation.png"
    criar_painel_opencv(pares_grid, caminho_grid, largura=320, altura=170, colunas=6)

    print(f"\nArquivos salvos: {caminho_grid.name}, {caminho_hist.name}, {caminho_csv.name}")

    if args.auto:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
