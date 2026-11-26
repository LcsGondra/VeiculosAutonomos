from pathlib import Path
import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DADOS_DIR = BASE_DIR / "dados"
AULA_DIR = BASE_DIR.parent.parent / "AulaVeiculosAutonomos"


# Resolve o diretorio do dataset Udacity (local em dados/ ou na pasta de aula)
def resolver_dir_udacity():
    local = DADOS_DIR / "udacity"
    if (local / "driving_log.csv").exists():
        return local
    aula = (
        AULA_DIR
        / "Workflow_Udacity_DeepLearning_Aula-20261111T001912Z-1-001"
        / "Workflow_Udacity_DeepLearning_Aula"
        / "VSCode_36_Exemplos"
        / "data"
        / "udacity"
    )
    if (aula / "driving_log.csv").exists():
        return aula
    raise FileNotFoundError("Dataset Udacity nao encontrado em dados/udacity nem em AulaVeiculosAutonomos.")


# Resolve o diretorio do dataset traffic_scenes (train/val/test)
def resolver_dir_traffic_scenes():
    local = DADOS_DIR / "traffic_scenes"
    if (local / "train").exists():
        return local
    aula = (
        AULA_DIR
        / "aula_cnn_completa-20261125T012529Z-1-001"
        / "aula_cnn_completa"
        / "VSCode"
        / "data"
        / "traffic_scenes"
    )
    if (aula / "train").exists():
        return aula
    raise FileNotFoundError("Dataset traffic_scenes nao encontrado em dados/traffic_scenes nem em AulaVeiculosAutonomos.")


# Pre-processa frame frontal estilo NVIDIA Dave-2: recorte da pista, resize 66x200 e normalizacao [-1, 1]
def preprocessar_dave2(img_bgr, largura=200, altura=66):
    h, _ = img_bgr.shape[:2]
    # Recorta o ceu (35% superior) e o capo (15% inferior) para focar na geometria da via
    y_ini = int(round(h * 0.35))
    y_fim = int(round(h * 0.85))
    recorte = img_bgr[y_ini:y_fim, :]
    yuv = cv2.cvtColor(recorte, cv2.COLOR_BGR2YUV)
    redim = cv2.resize(yuv, (largura, altura), interpolation=cv2.INTER_AREA)
    return (redim.astype(np.float32) / 127.5) - 1.0


# Monta e salva um grid comparativo de imagens com legendas em OpenCV
def criar_painel_opencv(pares, caminho_saida, largura=360, altura=210, colunas=4):
    quadros = []
    for legenda, imagem in pares:
        img = imagem.copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img_redim = cv2.resize(img, (largura, altura), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img_redim, (0, 0), (largura, 34), (22, 31, 46), -1)
        cv2.putText(
            img_redim,
            str(legenda)[:44],
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        quadros.append(img_redim)

    while len(quadros) % colunas != 0:
        quadros.append(np.full((altura, largura, 3), 24, dtype=np.uint8))

    linhas = [np.hstack(quadros[i : i + colunas]) for i in range(0, len(quadros), colunas)]
    painel = np.vstack(linhas)
    cv2.imwrite(str(caminho_saida), painel)
    return painel
