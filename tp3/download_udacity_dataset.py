# Baixa amostra do dataset Udacity Self-Driving (camera central + driving_log.csv) para dados/udacity/
# Fonte oficial da aula: https://github.com/YSHDK/car-sim-data
import argparse
import csv
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen


CSV_URL = "https://raw.githubusercontent.com/YSHDK/car-sim-data/master/driving_log.csv"
IMAGE_URL = "https://raw.githubusercontent.com/YSHDK/car-sim-data/master/IMG/"
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dados" / "udacity"
IMG_DIR = OUT / "IMG"


# Le o driving_log.csv remoto e extrai registros validos da camera central
def ler_registros_remotos():
    req = Request(CSV_URL, headers={"User-Agent": "Udacity-DL-TP3/1.0"})
    with urlopen(req, timeout=60) as resp:
        conteudo = resp.read().decode("utf-8", errors="replace")
    linhas = []
    for raw in csv.reader(io.StringIO(conteudo)):
        if len(raw) < 7:
            continue
        try:
            steering = float(raw[3].strip())
            throttle = float(raw[4].strip())
            brake = float(raw[5].strip())
            speed = float(raw[6].strip())
        except (ValueError, IndexError):
            continue
        nome_arq = Path(raw[0].strip()).name
        if nome_arq:
            linhas.append(
                {
                    "filename": nome_arq,
                    "steering": steering,
                    "throttle": throttle,
                    "brake": brake,
                    "speed": speed,
                }
            )
    return linhas


# Faz download de um unico frame com cache local e ate 3 tentativas
def baixar_um_frame(registro):
    nome_arq = registro["filename"]
    destino = IMG_DIR / nome_arq
    if destino.exists() and destino.stat().st_size > 0:
        return registro, True, "cached"
    url = IMAGE_URL + nome_arq
    for tentativa in range(3):
        try:
            req = Request(url, headers={"User-Agent": "Udacity-DL-TP3/1.0"})
            with urlopen(req, timeout=30) as resp:
                dados = resp.read()
            if len(dados) < 1000:
                raise IOError("Arquivo inesperadamente pequeno.")
            destino.write_bytes(dados)
            return registro, True, "downloaded"
        except Exception as exc:
            if tentativa == 2:
                return registro, False, str(exc)
            time.sleep(1.0 + tentativa)
    return registro, False, "erro desconhecido"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    linhas = ler_registros_remotos()
    if args.limit > 0 and len(linhas) > args.limit:
        linhas = random.Random(args.seed).sample(linhas, args.limit)
    print(f"Registros selecionados: {len(linhas)}")

    sucesso = []
    falhas = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futuros = [pool.submit(baixar_um_frame, row) for row in linhas]
        for idx, fut in enumerate(as_completed(futuros), 1):
            reg, ok, status = fut.result()
            if ok:
                sucesso.append(reg)
            else:
                falhas.append((reg["filename"], status))
            if idx % 250 == 0 or idx == len(futuros):
                print(f"Processados {idx}/{len(futuros)} | disponiveis: {len(sucesso)} | falhas: {len(falhas)}")

    csv_path = OUT / "driving_log.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["center", "left", "right", "steering", "throttle", "brake", "speed"])
        for row in sucesso:
            writer.writerow([f"IMG/{row['filename']}", "", "", row["steering"], row["throttle"], row["brake"], row["speed"]])

    print(f"Dataset preparado em: {OUT} ({len(sucesso)} imagens) | CSV: {csv_path}")


if __name__ == "__main__":
    main()
