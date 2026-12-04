import json
import math
import time
import unicodedata
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from simple_pid import PID


BASE_DIR = Path(__file__).resolve().parent
METRICAS_JSON = BASE_DIR / "at_metricas_resumo.json"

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


# Normaliza angulo em radianos para o intervalo [-pi, pi)
def normalizar_angulo(angulo):
    return float(math.atan2(math.sin(angulo), math.cos(angulo)))


# Carrega pesos YOLOv8n reaproveitando cache local ou baixando automaticamente via Ultralytics
def carregar_modelo_yolo():
    from ultralytics import YOLO

    candidatos = [
        BASE_DIR / "yolov8n.pt",
        BASE_DIR.parent / "tp2" / "yolov8n.pt",
        BASE_DIR.parent.parent / "yolov8n.pt",
    ]
    for cand in candidatos:
        if cand.exists():
            return YOLO(str(cand))
    return YOLO("yolov8n.pt")


# Atualiza secao especifica do arquivo JSON centralizado de metricas para auditoria automatizada
def registrar_metricas_json(chave, dados):
    conteudo = {}
    if METRICAS_JSON.exists():
        try:
            conteudo = json.loads(METRICAS_JSON.read_text(encoding="utf-8"))
        except Exception:
            conteudo = {}
    conteudo[chave] = dados
    METRICAS_JSON.write_text(json.dumps(conteudo, indent=2, ensure_ascii=False), encoding="utf-8")


# Cria ambiente MetaDrive com rotas procedurais aleatorias, trafego ativo e camera RGB frontal
def criar_ambiente_metadrive(
    mapa=4,
    render=False,
    horizonte=600,
    semente=100,
    trafego=0.14,
    resolucao=(640, 360),
    out_of_road_done=False,
    crash_done=False,
):
    from metadrive import MetaDriveEnv
    from metadrive.component.sensors.rgb_camera import RGBCamera

    largura, altura = int(resolucao[0]), int(resolucao[1])
    config = {
        "use_render": bool(render),
        "image_observation": True,
        "window_size": (largura, altura),
        "norm_pixel": False,
        "stack_size": 1,
        "sensors": {"rgb_camera": (RGBCamera, largura, altura)},
        "vehicle_config": {"image_source": "rgb_camera"},
        "map": mapa,
        "traffic_density": float(trafego),
        "horizon": int(horizonte),
        "num_scenarios": 1000,
        "start_seed": int(semente),
        "log_level": 50,
        "out_of_road_done": bool(out_of_road_done),
        "crash_vehicle_done": bool(crash_done),
        "crash_object_done": bool(crash_done),
    }
    return MetaDriveEnv(config)


# Extrai frame BGR uint8 da observacao do MetaDrive (Panda3D entrega canais em ordem BGR)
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


# Renderiza layout visto de cima (top-down) da rota com trafego e trajetoria do ego
def capturar_layout_topdown(env, tamanho=(520, 520), scaling=2.2):
    td_rgb = env.render(
        mode="top_down",
        window=False,
        screen_size=tamanho,
        scaling=scaling,
        draw_target_vehicle_trajectory=True,
    )
    return cv2.cvtColor(np.asarray(td_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)


# Detecta se houve colisao no passo atual do MetaDrive
def verificar_colisao_metadrive(info, agente):
    chaves_info = ("crash", "crash_vehicle", "crash_object", "crash_building")
    chaves_ag = ("crash_vehicle", "crash_object", "crash_building", "crashed")
    return any(bool(info.get(k, False)) for k in chaves_info) or any(
        bool(getattr(agente, k, False)) for k in chaves_ag
    )


# Pipeline classico de deteccao de faixas: BEV (homografia) + HLS + Sobel X + Hough + polinomio 2o grau em metros
class DetectorFaixasBEV:
    def __init__(self, largura_faixa_m=3.5, comprimento_bev_m=30.0):
        self.largura_faixa_m = float(largura_faixa_m)
        self.comprimento_bev_m = float(comprimento_bev_m)
        self._dim_cache = None
        self._M = None
        self._M_inv = None
        self.ultimo_desvio_m = 0.0
        self.ultimo_raio_m = 5000.0

    # Calcula matrizes de homografia perspectiva -> BEV e inversa conforme dimensao do frame
    def _garantir_matrizes(self, h, w):
        if self._dim_cache == (h, w):
            return
        src = np.float32(
            [
                [0.34 * w, 0.57 * h],
                [0.66 * w, 0.57 * h],
                [0.94 * w, 0.96 * h],
                [0.06 * w, 0.96 * h],
            ]
        )
        dst = np.float32(
            [
                [0.24 * w, 0.0],
                [0.76 * w, 0.0],
                [0.76 * w, float(h)],
                [0.24 * w, float(h)],
            ]
        )
        self._M = cv2.getPerspectiveTransform(src, dst)
        self._M_inv = cv2.getPerspectiveTransform(dst, src)
        self._dim_cache = (h, w)

    # Ajusta polinomio x(y) de 2o grau (se grande cobertura vertical) ou 1o grau em coordenadas BEV
    @staticmethod
    def _ajustar_lado(pontos):
        if len(pontos) < 4:
            return None
        arr = np.asarray(pontos, dtype=float)
        ys, xs = arr[:, 0], arr[:, 1]
        if np.ptp(ys) < 18.0:
            return None
        grau = 2 if (len(pontos) >= 8 and np.ptp(ys) >= 55.0) else 1
        try:
            fit = np.polyfit(ys, xs, grau)
            if len(fit) == 2:
                fit = np.array([0.0, fit[0], fit[1]], dtype=float)
            return fit
        except (ValueError, np.linalg.LinAlgError):
            return None

    # Calcula raio de curvatura metrico (m) usando derivada de polinomio x(y) no plano BEV
    def _curvatura_metros(self, poly_px, h, xm_per_pix):
        ym_per_pix = self.comprimento_bev_m / float(h)
        ys_px = np.linspace(0.0, float(h - 1), 40)
        xs_px = np.polyval(poly_px, ys_px)
        poly_m = np.polyfit(ys_px * ym_per_pix, xs_px * xm_per_pix, 2)
        y_eval = (h - 1) * ym_per_pix
        a, b = float(poly_m[0]), float(poly_m[1])
        denom = abs(2.0 * a)
        if denom < 1e-5:
            return 5000.0
        raio = ((1.0 + (2.0 * a * y_eval + b) ** 2) ** 1.5) / denom
        return float(np.clip(raio, 15.0, 5000.0))

    # Executa BEV + HLS + Sobel X + HoughLinesP e retorna desvio lateral em metros, curvatura e overlay
    def detectar(self, frame_bgr):
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        self._garantir_matrizes(h, w)

        bev = cv2.warpPerspective(frame_bgr, self._M, (w, h), flags=cv2.INTER_LINEAR)
        hls = cv2.cvtColor(bev, cv2.COLOR_BGR2HLS)
        canal_h, canal_l, canal_s = cv2.split(hls)

        # Mascara branca (L alto, S baixo) e amarela pura (H em [12, 34] sem verde da vegetacao)
        masc_branca = (canal_l >= 182) & (canal_s <= 55)
        masc_amarela = (canal_h >= 12) & (canal_h <= 34) & (canal_s >= 95) & (canal_l >= 90)
        masc_cor = ((masc_branca | masc_amarela).astype(np.uint8)) * 255

        # Gradiente Sobel X no canal de luminancia para bordas verticais no BEV
        sobel_x = np.abs(cv2.Sobel(canal_l, cv2.CV_64F, 1, 0, ksize=3))
        max_s = float(np.max(sobel_x))
        sobel_norm = np.uint8(255.0 * sobel_x / max_s) if max_s > 1e-6 else np.zeros((h, w), dtype=np.uint8)
        masc_sobel = ((sobel_norm >= 38) & (canal_l >= 125)).astype(np.uint8) * 255

        combinada = cv2.bitwise_or(masc_cor, masc_sobel)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
        combinada = cv2.morphologyEx(combinada, cv2.MORPH_CLOSE, kernel)

        bordas = cv2.Canny(combinada, 50, 140)
        linhas = cv2.HoughLinesP(bordas, 1, np.pi / 180.0, threshold=20, minLineLength=18, maxLineGap=45)

        pts_esq, pts_dir = [], []
        n_segmentos = 0
        meio_x = w * 0.5
        if linhas is not None:
            for x1, y1, x2, y2 in linhas.reshape(-1, 4):
                dx, dy = abs(x2 - x1), abs(y2 - y1)
                # No plano BEV, faixas longitudinais sao quase verticais (dy >> dx)
                if dy >= 12 and (dy / max(dx, 1)) >= 1.2:
                    n_segmentos += 1
                    xm = 0.5 * (x1 + x2)
                    if 0.08 * w <= xm < meio_x:
                        pts_esq.extend([(y1, x1), (y2, x2)])
                    elif meio_x <= xm <= 0.92 * w:
                        pts_dir.extend([(y1, x1), (y2, x2)])

        fit_esq = self._ajustar_lado(pts_esq)
        fit_dir = self._ajustar_lado(pts_dir)
        largura_nominal_px = 0.52 * w
        valido = False
        desvio_m = self.ultimo_desvio_m
        desvio_norm = self.ultimo_desvio_m / self.largura_faixa_m
        raio_curv_m = self.ultimo_raio_m
        largura_px = largura_nominal_px

        y_eval = float(h - 1)
        if fit_esq is not None and fit_dir is not None:
            xl = float(np.polyval(fit_esq, y_eval))
            xr = float(np.polyval(fit_dir, y_eval))
            larg_cand = xr - xl
            if (-0.15 * w <= xl <= 0.70 * w) and (0.30 * w <= xr <= 1.15 * w) and (0.24 * w <= larg_cand <= 0.86 * w):
                valido = True
                largura_px = larg_cand
                xm_per_pix = self.largura_faixa_m / largura_px
                centro_faixa = 0.5 * (xl + xr)
                # Sinal positivo quando o veiculo esta a direita do centro da faixa (padrao MetaDrive)
                desvio_m = float((meio_x - centro_faixa) * xm_per_pix)
                desvio_norm = float(desvio_m / self.largura_faixa_m)
                poly_centro = 0.5 * (fit_esq + fit_dir)
                raio_curv_m = self._curvatura_metros(poly_centro, h, xm_per_pix)
        elif fit_esq is not None or fit_dir is not None:
            xm_per_pix = self.largura_faixa_m / largura_nominal_px
            if fit_esq is not None:
                xl = float(np.polyval(fit_esq, y_eval))
                if -0.15 * w <= xl <= 0.65 * w:
                    fit_dir = fit_esq + np.array([0.0, 0.0, largura_nominal_px])
                    centro_faixa = xl + 0.5 * largura_nominal_px
                    cand_desvio = float((meio_x - centro_faixa) * xm_per_pix)
                    if abs(cand_desvio) <= 2.2:
                        valido = True
                        desvio_m = cand_desvio
                        desvio_norm = float(desvio_m / self.largura_faixa_m)
                        raio_curv_m = self._curvatura_metros(fit_esq, h, xm_per_pix)
            else:
                xr = float(np.polyval(fit_dir, y_eval))
                if 0.35 * w <= xr <= 1.15 * w:
                    fit_esq = fit_dir - np.array([0.0, 0.0, largura_nominal_px])
                    centro_faixa = xr - 0.5 * largura_nominal_px
                    cand_desvio = float((meio_x - centro_faixa) * xm_per_pix)
                    if abs(cand_desvio) <= 2.2:
                        valido = True
                        desvio_m = cand_desvio
                        desvio_norm = float(desvio_m / self.largura_faixa_m)
                        raio_curv_m = self._curvatura_metros(fit_dir, h, xm_per_pix)

        if valido:
            self.ultimo_desvio_m = desvio_m
            self.ultimo_raio_m = raio_curv_m

        overlay = frame_bgr.copy()
        if valido and fit_esq is not None and fit_dir is not None:
            mascara_bev = np.zeros_like(frame_bgr)
            ys = np.linspace(0, h - 1, 36)
            xs_l = np.clip(np.polyval(fit_esq, ys), 0, w - 1)
            xs_r = np.clip(np.polyval(fit_dir, ys), 0, w - 1)
            pts_l = np.array([np.transpose(np.vstack([xs_l, ys]))], dtype=np.int32)
            pts_r = np.array([np.flipud(np.transpose(np.vstack([xs_r, ys])))], dtype=np.int32)
            poligono = np.hstack((pts_l, pts_r))
            cv2.fillPoly(mascara_bev, poligono, (30, 175, 70))
            cv2.polylines(mascara_bev, pts_l, False, (0, 235, 255), 5, cv2.LINE_AA)
            cv2.polylines(mascara_bev, pts_r, False, (0, 165, 255), 5, cv2.LINE_AA)
            projecao = cv2.warpPerspective(mascara_bev, self._M_inv, (w, h))
            overlay = cv2.addWeighted(overlay, 1.0, projecao, 0.38, 0.0)

        latencia_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "valido": bool(valido),
            "desvio_m": float(desvio_m),
            "desvio_norm": float(desvio_norm),
            "raio_curvatura_m": float(raio_curv_m),
            "curvatura_inv_m": float(1.0 / max(raio_curv_m, 1.0)),
            "n_segmentos": int(n_segmentos),
            "overlay_bgr": overlay,
            "bev_bgr": bev,
            "mascara_bev": combinada,
            "latencia_ms": float(latencia_ms),
        }


# Rastreamento por fluxo optico Lucas-Kanade sobre keypoints Shi-Tomasi com vetores desenhados
class EstimadorFluxoOpticoLK:
    def __init__(self, max_corners=180, quality_level=0.015, min_distance=10, min_amostras_cal=20):
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = int(min_distance)
        self.min_amostras_cal = int(min_amostras_cal)
        self.gray_anterior = None
        self.amostras_fluxo = []
        self.amostras_vel = []
        self.coeficientes = None
        self.r2 = None

    def reset(self):
        self.gray_anterior = None
        self.amostras_fluxo.clear()
        self.amostras_vel.clear()
        self.coeficientes = None
        self.r2 = None

    # Atualiza fluxo optico entre frames consecutivos, desenha vetores de deslocamento e estima velocidade
    def atualizar(self, frame_bgr, dt, vel_ref_mps=None, frame_vis=None):
        t0 = time.perf_counter()
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        vis = frame_vis.copy() if frame_vis is not None else frame_bgr.copy()

        fluxo_px_s = 0.0
        divergencia_central = 0.0
        n_rastreados = 0
        if self.gray_anterior is not None:
            mascara_roi = np.zeros_like(gray)
            mascara_roi[int(0.28 * h) : int(0.92 * h), int(0.05 * w) : int(0.95 * w)] = 255
            p0 = cv2.goodFeaturesToTrack(
                self.gray_anterior,
                maxCorners=self.max_corners,
                qualityLevel=self.quality_level,
                minDistance=self.min_distance,
                mask=mascara_roi,
                blockSize=7,
            )
            if p0 is not None and len(p0) > 0:
                p1, status, _ = cv2.calcOpticalFlowPyrLK(
                    self.gray_anterior,
                    gray,
                    p0,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                )
                if p1 is not None and status is not None:
                    validos = status.reshape(-1) == 1
                    ant = p0.reshape(-1, 2)[validos]
                    nov = p1.reshape(-1, 2)[validos]
                    if len(nov) > 0:
                        vetores = nov - ant
                        mags = np.linalg.norm(vetores, axis=1)
                        n_rastreados = int(len(nov))
                        fluxo_px_s = float(np.median(mags) / max(float(dt), 1e-6))

                        # Divergencia na regiao central (estimativa qualitativa de aproximacao de obstaculo)
                        mask_centro = (ant[:, 0] >= 0.30 * w) & (ant[:, 0] <= 0.70 * w) & (ant[:, 1] >= 0.42 * h)
                        if np.any(mask_centro):
                            divergencia_central = float(np.median(mags[mask_centro]) / max(float(dt), 1e-6))

                        # Desenha vetores de deslocamento (ampliados 2.5x para legibilidade visual)
                        for (x0, y0), (dx, dy) in zip(ant[::2], vetores[::2]):
                            x1 = int(np.clip(x0 + dx * 2.5, 0, w - 1))
                            y1 = int(np.clip(y0 + dy * 2.5, 0, h - 1))
                            cv2.arrowedLine(
                                vis,
                                (int(x0), int(y0)),
                                (x1, y1),
                                (255, 220, 40),
                                1,
                                cv2.LINE_AA,
                                tipLength=0.35,
                            )
                            cv2.circle(vis, (int(x0), int(y0)), 2, (0, 255, 255), -1)

        self.gray_anterior = gray
        if vel_ref_mps is not None and n_rastreados >= 8 and fluxo_px_s > 0.5:
            self.amostras_fluxo.append(fluxo_px_s)
            self.amostras_vel.append(float(vel_ref_mps))
            if len(self.amostras_fluxo) >= self.min_amostras_cal:
                x = np.asarray(self.amostras_fluxo, dtype=float)
                y = np.asarray(self.amostras_vel, dtype=float)
                if np.ptp(x) > 1e-2:
                    coef = np.polyfit(x, y, 1)
                    pred = np.polyval(coef, x)
                    ss_res = float(np.sum((y - pred) ** 2))
                    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
                    self.coeficientes = coef
                    self.r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else 0.0

        vel_est = None
        if self.coeficientes is not None:
            vel_est = float(max(0.0, np.polyval(self.coeficientes, fluxo_px_s)))

        latencia_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "fluxo_px_s": float(fluxo_px_s),
            "divergencia_central_px_s": float(divergencia_central),
            "vel_est_mps": vel_est,
            "n_rastreados": int(n_rastreados),
            "calibracao_r2": self.r2,
            "overlay_bgr": vis,
            "latencia_ms": float(latencia_ms),
        }


# Detector de trafego baseado em YOLOv8n com proxy visual de risco (caixa 2D nao mede distancia metrica)
class DetectorTrafegoYOLO:
    def __init__(self, imgsz=320, conf=0.22):
        self.modelo = carregar_modelo_yolo()
        self.imgsz = int(imgsz)
        self.conf = float(conf)

    def warmup(self, frame_bgr):
        self.detectar(frame_bgr)

    # Executa YOLOv8n no frame BGR e avalia risco visual por corredor, base e area relativa da caixa 2D
    def detectar(self, frame_bgr, frame_vis=None):
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        vis = frame_vis.copy() if frame_vis is not None else frame_bgr.copy()
        res = self.modelo.predict(source=frame_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]

        deteccoes = []
        pedestre_proximo = False
        risco_frontal = False
        risco_severo_visual = False
        esq_bloqueada = False
        dir_bloqueada = False
        area_frontal_max = 0.0
        n_pedestres = 0
        n_veiculos = 0

        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), cid, prob in zip(boxes, cls_ids, confs):
                nome = str(res.names[int(cid)])
                if nome not in CLASSES_YOLO_TRAFEGO:
                    continue
                x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
                cx_norm = float(0.5 * (x1 + x2) / max(w, 1))
                bottom_norm = float(y2 / max(h, 1))
                area_rel = float(max(0.0, (x2 - x1) * (y2 - y1)) / max(float(w * h), 1.0))

                eh_pedestre = nome == "person"
                eh_veiculo = nome in ("car", "truck", "bus", "motorcycle", "bicycle")
                if eh_pedestre:
                    n_pedestres += 1
                    if 0.18 <= cx_norm <= 0.82 and bottom_norm >= 0.48 and area_rel >= 0.003:
                        pedestre_proximo = True
                elif eh_veiculo:
                    n_veiculos += 1

                # Proxy visual de corredor frontal e obstrucao lateral (sem converter caixa 2D em metros)
                no_corredor = eh_veiculo and (0.32 <= cx_norm <= 0.68) and (bottom_norm >= 0.50) and (area_rel >= 0.007)
                if no_corredor:
                    risco_frontal = True
                    area_frontal_max = max(area_frontal_max, area_rel)
                    if bottom_norm >= 0.64 or area_rel >= 0.025:
                        risco_severo_visual = True

                if (eh_veiculo or eh_pedestre) and bottom_norm >= 0.48 and area_rel >= 0.004:
                    if cx_norm < 0.43:
                        esq_bloqueada = True
                    if cx_norm > 0.57:
                        dir_bloqueada = True

                em_alerta = no_corredor or (eh_pedestre and pedestre_proximo)
                cor = (0, 50, 255) if em_alerta else CLASSES_YOLO_TRAFEGO[nome]
                cv2.rectangle(vis, (x1i, y1i), (x2i, y2i), cor, 2)
                rotulo = f"{nome} {float(prob):.2f}" + (" [!]" if em_alerta else "")
                (tw, th), _ = cv2.getTextSize(rotulo, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                cv2.rectangle(vis, (x1i, max(0, y1i - th - 6)), (x1i + tw + 6, max(th + 6, y1i)), cor, -1)
                cv2.putText(
                    vis,
                    rotulo,
                    (x1i + 3, max(th + 2, y1i - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (15, 15, 15),
                    1,
                    cv2.LINE_AA,
                )
                deteccoes.append(
                    {
                        "classe": nome,
                        "confianca": float(prob),
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "cx_norm": round(cx_norm, 4),
                        "bottom_norm": round(bottom_norm, 4),
                        "area_rel": round(area_rel, 5),
                        "no_corredor": bool(no_corredor),
                    }
                )

        latencia_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "deteccoes": deteccoes,
            "contagem": len(deteccoes),
            "n_pedestres": int(n_pedestres),
            "n_veiculos": int(n_veiculos),
            "pedestre_proximo": bool(pedestre_proximo),
            "risco_frontal": bool(risco_frontal),
            "risco_severo_visual": bool(risco_severo_visual),
            "esq_livre_visual": not esq_bloqueada,
            "dir_livre_visual": not dir_bloqueada,
            "area_frontal_max": float(area_frontal_max),
            "overlay_bgr": vis,
            "latencia_ms": float(latencia_ms),
        }


# Planejador de mudanca de faixa baseado em Spline Cubica C1 (derivadas nulas nas extremidades)
class PlanejadorSplineMudancaFaixa:
    def __init__(self, comprimento_m=40.0):
        self.comprimento_m = float(comprimento_m)
        self.curva = None
        self.offset_ini_m = 0.0
        self.offset_fim_m = 0.0
        self.progresso_m = 0.0
        self.ativo = False

    def iniciar(self, offset_atual_m, deslocamento_m=3.5, comprimento_m=None):
        self.comprimento_m = float(comprimento_m or self.comprimento_m)
        self.offset_ini_m = float(offset_atual_m)
        self.offset_fim_m = float(offset_atual_m + deslocamento_m)
        self.curva = CubicSpline(
            [0.0, self.comprimento_m],
            [self.offset_ini_m, self.offset_fim_m],
            bc_type=((1, 0.0), (1, 0.0)),
        )
        self.progresso_m = 0.0
        self.ativo = True

    def avancar(self, delta_s_m):
        if not self.ativo or self.curva is None:
            return self.offset_ini_m
        self.progresso_m = min(self.comprimento_m, self.progresso_m + max(0.0, float(delta_s_m)))
        valor = float(self.curva(self.progresso_m))
        if self.progresso_m >= self.comprimento_m:
            self.ativo = False
        return valor

    def reset(self):
        self.curva = None
        self.progresso_m = 0.0
        self.ativo = False


# Controlador PID lateral e longitudinal para o simulador MetaDrive usando simple-pid
class ControladorPIDMetaDrive:
    def __init__(self, vel_alvo_mps=11.0, kp_lat=0.28, ki_lat=0.002, kd_lat=0.09):
        self.pid_lat = PID(
            kp_lat,
            ki_lat,
            kd_lat,
            setpoint=0.0,
            sample_time=None,
            output_limits=(-0.55, 0.55),
        )
        self.pid_vel = PID(
            0.20,
            0.015,
            0.02,
            setpoint=float(vel_alvo_mps),
            sample_time=None,
            output_limits=(-1.0, 1.0),
        )

    def calcular(self, erro_lat_m, erro_heading_rad, vel_atual_mps, vel_alvo_mps, dt):
        self.pid_vel.setpoint = float(vel_alvo_mps)
        # Em MetaDrive: lat>0 indica veiculo a direita da faixa e steer>0 vira a esquerda;
        # portanto nega-se a saida do PID(setpoint=0)(lat) e subtrai-se o termo de heading
        sinal_lat = -float(self.pid_lat(float(erro_lat_m), dt=dt)) - 0.85 * float(erro_heading_rad)
        sinal_long = float(self.pid_vel(float(vel_atual_mps), dt=dt))
        return float(np.clip(sinal_lat, -0.85, 0.85)), float(np.clip(sinal_long, -1.0, 1.0))

    def reset(self):
        self.pid_lat.reset()
        self.pid_vel.reset()


# Monta painel multi-quadros em OpenCV com barra de titulo legivel para evidencias de relatorio
def criar_painel_opencv(pares, caminho_saida, largura=440, altura=250, colunas=3):
    quadros = []
    for legenda, imagem in pares:
        img = imagem.copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        redim = cv2.resize(img, (largura, altura), interpolation=cv2.INTER_AREA)
        cv2.rectangle(redim, (0, 0), (largura, 32), (20, 28, 42), -1)
        texto_ascii = unicodedata.normalize("NFKD", str(legenda)).encode("ascii", "ignore").decode("ascii")
        cv2.putText(
            redim,
            texto_ascii[:62],
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        quadros.append(redim)
    while len(quadros) % colunas != 0:
        quadros.append(np.full((altura, largura, 3), 24, dtype=np.uint8))
    linhas = [np.hstack(quadros[i : i + colunas]) for i in range(0, len(quadros), colunas)]
    painel = np.vstack(linhas)
    cv2.imwrite(str(caminho_saida), painel)
    return painel
