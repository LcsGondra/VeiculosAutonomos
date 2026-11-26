from pathlib import Path
import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DADOS_DIR = BASE_DIR / "dados"
AULA_DIR = BASE_DIR.parent.parent / "AulaVeiculosAutonomos"

CLASSES_YOLO_TRAFEGO = {
    "car": (40, 220, 60),
    "truck": (0, 180, 255),
    "bus": (0, 140, 255),
    "person": (60, 60, 255),
    "bicycle": (255, 200, 0),
    "motorcycle": (255, 120, 0),
    "traffic light": (0, 255, 255),
    "stop sign": (180, 60, 255),
}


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
    raise FileNotFoundError(
        "Dataset Udacity nao encontrado em dados/udacity. Execute: python download_udacity_dataset.py --limit 2500"
    )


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


# Carrega pesos YOLOv8n reaproveitando cache local em tp2/ ou baixando automaticamente
def carregar_modelo_yolo():
    from ultralytics import YOLO

    candidatos = [BASE_DIR / "yolov8n.pt", BASE_DIR.parent / "tp2" / "yolov8n.pt"]
    for cand in candidatos:
        if cand.exists():
            return YOLO(str(cand))
    return YOLO("yolov8n.pt")


# Detecta segmentos de faixas brancas/amarelas na metade inferior da camera frontal
def detectar_faixas_camera(frame_bgr):
    h, w = frame_bgr.shape[:2]
    hls = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HLS)
    canal_h = hls[:, :, 0]
    canal_l = hls[:, :, 1]
    canal_s = hls[:, :, 2]

    # Segmentacao cromatica: branco (L alto, S baixo) e amarelo puro (H em [12, 32], excluindo verde dos morros)
    masc_branca = (canal_l >= 188) & (canal_s <= 45)
    masc_amarela = (canal_h >= 12) & (canal_h <= 32) & (canal_s >= 110) & (canal_l >= 100)
    masc_cor = ((masc_branca | masc_amarela).astype(np.uint8)) * 255

    roi = np.zeros_like(masc_cor)
    poly = np.array(
        [[(0, h - 1), (int(0.22 * w), int(0.56 * h)), (int(0.78 * w), int(0.56 * h)), (w - 1, h - 1)]],
        dtype=np.int32,
    )
    cv2.fillPoly(roi, poly, 255)
    bordas = cv2.Canny(cv2.bitwise_and(masc_cor, roi), 55, 150)
    linhas = cv2.HoughLinesP(bordas, 1, np.pi / 180.0, threshold=18, minLineLength=18, maxLineGap=22)

    segmentos = []
    if linhas is not None:
        for x1, y1, x2, y2 in linhas.reshape(-1, 4):
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            # Filtra linhas quase horizontais que pertencem a horizonte ou borda de morro
            if dy >= 8 and (dy / max(dx, 1)) >= 0.18:
                segmentos.append((int(x1), int(y1), int(x2), int(y2)))
    return segmentos


# Sobrepoe na imagem da camera as deteccoes de veiculos (YOLOv8n), faixas (Hough) e vetor de steering
def anotar_deteccoes_camera(frame_bgr, modelo_yolo, steering, throttle, steering_ref=None, conf_min=0.16):
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # 1) Deteccao de faixas de rolamento na ROI da pista
    segmentos = detectar_faixas_camera(frame_bgr)
    for x1, y1, x2, y2 in segmentos[:24]:
        cv2.line(vis, (x1, y1), (x2, y2), (0, 235, 255), 2, cv2.LINE_AA)

    # 2) Deteccao de veiculos e obstaculos via YOLOv8n
    deteccoes = []
    if modelo_yolo is not None:
        res = modelo_yolo.predict(source=frame_bgr, imgsz=640, conf=conf_min, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), cid, prob in zip(boxes, cls_ids, confs):
                nome_cls = str(res.names[int(cid)])
                if nome_cls not in CLASSES_YOLO_TRAFEGO:
                    continue
                cor = CLASSES_YOLO_TRAFEGO[nome_cls]
                p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                cv2.rectangle(vis, p1, p2, cor, 2)
                rotulo = f"{nome_cls} {float(prob):.2f}"
                (tw, th), _ = cv2.getTextSize(rotulo, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(vis, (p1[0], max(0, p1[1] - th - 6)), (p1[0] + tw + 6, max(th + 6, p1[1])), cor, -1)
                cv2.putText(
                    vis,
                    rotulo,
                    (p1[0] + 3, max(th + 2, p1[1] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (15, 15, 15),
                    1,
                    cv2.LINE_AA,
                )
                deteccoes.append((nome_cls, float(prob)))

    # 3) Vetor direcional de steering predito pela CNN (verde) e referencia do perito (magenta)
    origem = (w // 2, h - 10)
    comprimento = int(h * 0.22)
    if steering_ref is not None:
        ang_ref = -float(steering_ref) * np.deg2rad(42.0)
        dest_ref = (
            int(round(origem[0] + comprimento * np.sin(ang_ref))),
            int(round(origem[1] - comprimento * np.cos(ang_ref))),
        )
        cv2.arrowedLine(vis, origem, dest_ref, (255, 80, 220), 2, cv2.LINE_AA, tipLength=0.28)

    ang_bc = -float(steering) * np.deg2rad(42.0)
    dest_bc = (
        int(round(origem[0] + comprimento * np.sin(ang_bc))),
        int(round(origem[1] - comprimento * np.cos(ang_bc))),
    )
    cv2.arrowedLine(vis, origem, dest_bc, (60, 255, 80), 3, cv2.LINE_AA, tipLength=0.28)
    cv2.circle(vis, origem, 4, (255, 255, 255), -1, cv2.LINE_AA)

    return vis, deteccoes, len(segmentos)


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
            str(legenda)[:48],
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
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
