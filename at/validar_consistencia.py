import json
import py_compile
import re
import sys
import zipfile
from pathlib import Path
import nbformat
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
SCRIPTS_PY = [
    "utils.py",
    "ex1a.py",
    "ex1b.py",
    "ex2a.py",
    "ex2b.py",
    "ex3a.py",
    "ex3b.py",
    "ex4a.py",
    "gerar_notebook_diagrama.py",
    "validar_consistencia.py",
]

ARQUIVOS_OBRIGATORIOS = [
    "requirements.txt",
    "utils.py",
    "ex1a.py",
    "ex1b.py",
    "ex2a.py",
    "ex2b.py",
    "ex3a.py",
    "ex3b.py",
    "ex4a.py",
    "at-1a_gantt_estados.png",
    "at-1a_feed_fsm.png",
    "at-1a_steps_500.csv",
    "at-1a_transicoes_500.csv",
    "at-1b_episodios.csv",
    "at-1b_steps_latencia.csv",
    "at-1b_latencia_modulos.png",
    "at-1b_percepcao_integrada.png",
    "at-1b_diagrama_blocos.png",
    "at-2a_mapa_icp_drift.png",
    "at-2a_icp_metricas.csv",
    "at-2a_scans_lidar.npz",
    "at-2b_ekf_slam_elipses.png",
    "at-2b_erro_ekf_vs_icp.png",
    "at-2b_ekf_metricas.csv",
    "at-3a_curvas_ppo_dqn.png",
    "at-3a_avaliacao_20eps.csv",
    "at-3a_ppo_best.zip",
    "at-3a_dqn_best.zip",
    "at-3b_finetuning_bc_rl.png",
    "at-3b_comparacao_bc_pid_rl.csv",
    "at-3b_bc_rl_best.zip",
    "at-4a_metricas_5eps.csv",
    "at-4a_steps_metricas.csv",
    "at-4a_agente_episodio.mp4",
    "at-4a_painel_deteccoes.png",
    "at-4a_topdown.png",
    "at-4a_metricas_5eps.png",
    "arquitetura_sae_l4.md",
    "at_notebook_diagrama.ipynb",
    "relatorio_at.md",
    "at_metricas_resumo.json",
]


# Verifica se um numero formatado aparece no relatorio (aceita ponto ou virgula decimal)
def valor_presente_no_texto(texto, valor, casas=2):
    fmt_ponto = f"{float(valor):.{casas}f}"
    fmt_virgula = fmt_ponto.replace(".", ",")
    return (fmt_ponto in texto) or (fmt_virgula in texto)


def main():
    erros = []
    avisos = []

    print("=== Auditoria Automatizada de Consistencia — AT Veiculos Autonomos (DR4) ===")

    # 1) Compilacao de sintaxe e ausencia de docstrings com aspas triplas
    for nome in SCRIPTS_PY:
        arq = BASE_DIR / nome
        if not arq.exists():
            erros.append(f"Script ausente: {nome}")
            continue
        try:
            py_compile.compile(str(arq), doraise=True)
        except py_compile.PyCompileError as exc:
            erros.append(f"Erro de sintaxe em {nome}: {exc}")
        txt = arq.read_text(encoding="utf-8")
        if (chr(34) * 3) in txt or (chr(39) * 3) in txt:
            erros.append(f"Aspas triplas detectadas em {nome} (usar apenas comentarios com #)")

    # 2) Presenca de todos os artefatos obrigatorios
    for nome in ARQUIVOS_OBRIGATORIOS:
        arq = BASE_DIR / nome
        if not arq.exists() or arq.stat().st_size == 0:
            erros.append(f"Artefato obrigatorio ausente ou vazio: {nome}")

    # 3) Validacao do documento de arquitetura SAE L4 (>= 1000 palavras e 6 secoes obrigatorias)
    arq_sae = BASE_DIR / "arquitetura_sae_l4.md"
    if arq_sae.exists():
        txt_sae = arq_sae.read_text(encoding="utf-8")
        palavras = len(re.findall(r"\b[\wÀ-ÿ]+\b", txt_sae))
        print(f"arquitetura_sae_l4.md : {palavras} palavras (minimo exigido = 1000)")
        if palavras < 1000:
            erros.append(f"arquitetura_sae_l4.md tem apenas {palavras} palavras (< 1000)")
        for termo in ("Sensores", "Arquitetura de Software", "DR2", "Hardware Embarcado", "Falha", "Roadmap", "UL 4600", "21434"):
            if termo.lower() not in txt_sae.lower():
                erros.append(f"Secao/termo obrigatorio ausente em arquitetura_sae_l4.md: {termo}")

    # 4) Validacao do notebook .ipynb
    arq_nb = BASE_DIR / "at_notebook_diagrama.ipynb"
    if arq_nb.exists():
        try:
            nb = nbformat.read(str(arq_nb), as_version=4)
            nbformat.validate(nb)
            print(f"at_notebook_diagrama.ipynb : valido ({len(nb.cells)} celulas)")
        except Exception as exc:
            erros.append(f"Notebook invalido: {exc}")

    # 5) Cruzamento numerico estrito CSV <-> relatorio_at.md
    arq_rel = BASE_DIR / "relatorio_at.md"
    arq_json = BASE_DIR / "at_metricas_resumo.json"
    if arq_rel.exists() and arq_json.exists():
        txt_rel = arq_rel.read_text(encoding="utf-8")
        metricas = json.loads(arq_json.read_text(encoding="utf-8"))

        # Conferencia direta com os CSVs reais
        df_1b = pd.read_csv(BASE_DIR / "at-1b_episodios.csv")
        df_2a = pd.read_csv(BASE_DIR / "at-2a_icp_metricas.csv")
        df_2b = pd.read_csv(BASE_DIR / "at-2b_ekf_metricas.csv")
        df_3a = pd.read_csv(BASE_DIR / "at-3a_avaliacao_20eps.csv")
        df_3b = pd.read_csv(BASE_DIR / "at-3b_comparacao_bc_pid_rl.csv")
        df_4a = pd.read_csv(BASE_DIR / "at-4a_metricas_5eps.csv")

        checagens = [
            ("Ex 1B distancia media", float(df_1b["distancia_m"].mean()), 2),
            ("Ex 1B latencia total media", metricas["ex1b"]["lat_total_ms"], 2),
            ("Ex 2A drift final ICP", float(df_2a["erro_posicao_m"].iloc[-1]), 4),
            ("Ex 2B erro medio EKF", float(df_2b["erro_ekf_m"].mean()), 4),
            ("Ex 2B reducao erro medio", metricas["ex2b"]["reducao_erro_medio_pct"], 2),
            ("Ex 3A recompensa PPO", float(df_3a.loc[df_3a["algoritmo"] == "PPO", "recompensa_media"].iloc[0]), 3),
            ("Ex 3A recompensa DQN", float(df_3a.loc[df_3a["algoritmo"] == "DQN", "recompensa_media"].iloc[0]), 3),
            ("Ex 3B recompensa BC", float(df_3b.loc[df_3b["abordagem"].str.contains(r"BC \(Imit"), "recompensa_media"].iloc[0]), 3),
            ("Ex 3B recompensa PID", float(df_3b.loc[df_3b["abordagem"].str.contains("PID"), "recompensa_media"].iloc[0]), 3),
            ("Ex 3B recompensa BC->RL", float(df_3b.loc[df_3b["abordagem"].str.contains("BC -> RL"), "recompensa_media"].iloc[0]), 3),
            ("Ex 4A FPS pipeline", float(df_4a["fps_pipeline"].mean()), 2),
            ("Ex 4A FPS loop fechado", float(df_4a["fps_medio"].mean()), 2),
            ("Ex 4A distancia media", float(df_4a["distancia_m"].mean()), 2),
            ("Ex 4A pct dentro faixa", float(df_4a["pct_dentro_faixa"].mean()), 2),
        ]
        for rotulo, val, casas in checagens:
            if not valor_presente_no_texto(txt_rel, val, casas):
                erros.append(f"Divergencia numerica no relatorio_at.md para [{rotulo}]: esperado {val:.{casas}f}")
        print(f"Cruzamento CSV <-> relatorio_at.md : {len(checagens)} metricas verificadas")

    # 6) Checagem opcional do pacote ZIP final (< 20 MB e contendo video Ex 4A)
    zip_cand = BASE_DIR.parent.parent / "documentosDeEntrega" / "Lucas_Gondra_DR4_AT(VeiculosAutonomos).zip"
    if zip_cand.exists():
        tam_mb = zip_cand.stat().st_size / (1024.0 * 1024.0)
        with zipfile.ZipFile(zip_cand, "r") as zf:
            nomes_zip = zf.namelist()
        tem_video = any(n.endswith("at-4a_agente_episodio.mp4") for n in nomes_zip)
        print(f"Pacote ZIP final : {tam_mb:.2f} MB | {len(nomes_zip)} arquivos | video Ex 4A incluso={tem_video}")
        if tam_mb >= 20.0:
            erros.append(f"ZIP excedeu limite de 20 MB ({tam_mb:.2f} MB)")
        if not tem_video:
            erros.append("Video at-4a_agente_episodio.mp4 ausente no ZIP")
    else:
        avisos.append("ZIP ainda nao gerado (sera verificado apos empacotamento)")

    for av in avisos:
        print(f"[AVISO] {av}")
    if erros:
        print("\n=== FALHAS ENCONTRADAS ===")
        for err in erros:
            print(f"[ERRO] {err}")
        sys.exit(1)

    print("\nRESULTADO FINAL DA AUDITORIA: PASS (100% consistente e reprodutivel)")


if __name__ == "__main__":
    main()
