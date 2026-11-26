# Relatório Técnico — TP3: Deep Learning, Behavioral Cloning e Controle PID para Veículos Autônomos (DR4)

**Aluno:** Lucas Dias de Gondra (`lucas.gondra@al.infnet.edu.br`)  
**Disciplina:** Veículos Autônomos (DR4) — Instituto Infnet  
**Repositório:** https://github.com/LcsGondra/VeiculosAutonomos/tree/main/tp3  

---

## 1. Ambiente, Instalação e Execução dos Scripts

```powershell
# Instalação das dependências no ambiente Windows/PowerShell
cd VeiculosAutonomos\tp3
pip install -r requirements.txt

# Setup inicial dos assets/datasets baixados sob demanda (omitidos do ZIP para manter < 20 MB)
python download_udacity_dataset.py --limit 2500
python -m metadrive.pull_asset

# Execução individual de cada exercício (modo --auto salva gráficos/CSVs sem bloquear em janelas)
python ex1a.py --auto
python ex1b.py --auto
python ex2a.py --auto
python ex2b.py --auto
python ex3a.py --auto
python ex3b.py --auto
python ex4a.py --auto
python ex4b.py --auto
```

> **Reprodutibilidade e tamanho do pacote `.ZIP`:** O pacote `.ZIP` contém todos os códigos `.py`, o relatório `.md`, todas as evidências geradas (`.png`, `.csv`, `.json`) e o dataset compacto `dados/traffic_scenes/` (`1,1 MB`). Arquivos pesados baixáveis no setup — `dados/udacity/` (`21,3 MB`, baixado via `download_udacity_dataset.py`), pesos `yolov8n.pt` (baixado automaticamente pela `ultralytics`), `*.keras` (gerado por `ex3a.py`) e assets do MetaDrive (`python -m metadrive.pull_asset`) — ficam fora do `.ZIP` para manter o arquivo bem abaixo do limite de `20 MB`.

---

## 2. Exercício 1 — Workflow de Deep Learning para Direção Autônoma

### 2.1 Item A: Preparação de Dataset, Split 70/15/15, Balanceamento e Augmentation (`ex1a.py`)
- **Decisões técnicas:** O dataset Udacity (`2.500` frames e ângulos de steering) foi discretizado em 21 bins (agrupando caudas raras com menos de 4 amostras) para aplicar split estratificado `70/15/15` (`1.750` treino / `375` validação / `375` teste). No conjunto de treino, aplicou-se limitação por bin (`max_por_bin=95`) reduzindo o pico central `[-0.11, +0.11)` de `1.130` para `168` amostras (`1.750 -> 788`, redução de `55,0%` do viés central). O pipeline OpenCV implementa flip horizontal com inversão de steering (`-y`), brilho aleatório (canal V em HSV), sombra sintética diagonal (canal L em HLS) e recorte aleatório da região inferior, exibidos em grid alinhado `4×6` (4 transformações × 6 amostras).
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\tp3> python ex1a.py --auto
=== TP3 - Exercicio 1A: Preparacao, Balanceamento e Augmentation do Dataset ===
Dataset Udacity carregado : 2500 amostras
Split Estratificado       : Treino=1750 (70.00%) | Val=375 (15.00%) | Teste=375 (15.00%)
Balanceamento do Treino   : 1750 -> 788 amostras (reducao de 55.0% do vies central)

--- Histograma de Steering (Treino Antes vs Apos Balanceamento) ---
Faixa Steering         |    Antes |  Apos Bal.
----------------------------------------------
[-1.00, -0.78)         |       44 |         44
[-0.78, -0.56)         |       51 |         51
[-0.56, -0.33)         |       98 |         98
[-0.33, -0.11)         |      134 |        134
[-0.11, +0.11)         |     1130 |        168
[+0.11, +0.33)         |      117 |        117
[+0.33, +0.56)         |       98 |         98
[+0.56, +0.78)         |       39 |         39
[+0.78, +1.00)         |       39 |         39

Arquivos salvos: tp3-1a_grid_4x6_augmentation.png, tp3-1a_histograma_balanceamento.png, tp3-1a_splits.csv
```

![Histograma de Balanceamento](tp3-1a_histograma_balanceamento.png)
![Grid 4x6 Augmentation](tp3-1a_grid_4x6_augmentation.png)

### 2.2 Item B: CNN de Regressão NVIDIA Dave-2 e Análise de Erros (`ex1b.py`)
- **Decisões técnicas:** Arquitetura inspirada na NVIDIA Dave-2 (`66x200x3` em YUV normalizado em `[-1, 1]`) com 4 blocos `Conv2D + BatchNormalization` (`24, 36, 48, 64` filtros) e `MaxPooling2D`, camadas `Dense(100 -> 50 -> 10 -> 1)` com `Dropout(0.5)` e `Dropout(0.3)`, perda `MSE`, métrica `MAE`, `EarlyStopping(patience=10)` e `ReduceLROnPlateau`.
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\tp3> python ex1b.py --auto
=== TP3 - Exercicio 1B: CNN de Regressao (Dave-2) para Predicao de Steering ===
Amostras Treino (c/ aug)   : 1576 | Val: 375 | Teste: 375
Epocas executadas          : 31 (EarlyStopping patience=10)
Melhor Val Loss (MSE)      : 0.04901
Teste MSE                  : 0.04886
Teste MAE (normalizado)    : 0.16264
Teste MAE (em graus, +-25) : 4.066 graus

--- 5 Exemplos de Teste com Maior Erro Absoluto ---
Rank  | Arquivo                            |     Real |  Predito |  Erro Abs | Erro (graus)
----------------------------------------------------------------------------------------
#1    | center_2019_05_22_07_12_41_128.jpg |  -1.0000 |  -0.2233 |    0.7767 |       19.42°
#2    | center_2019_05_22_07_11_57_009.jpg |  -1.0000 |  -0.2563 |    0.7437 |       18.59°
#3    | center_2019_05_22_07_14_16_513.jpg |  +1.0000 |  +0.2702 |    0.7298 |       18.24°
#4    | center_2019_05_22_07_13_45_734.jpg |  -0.9482 |  -0.2359 |    0.7123 |       17.81°
#5    | center_2019_05_22_07_15_08_178.jpg |  -0.9420 |  -0.2476 |    0.6944 |       17.36°

Arquivos salvos: tp3-1b_curvas_treino.png, tp3-1b_5_maiores_erros.png, tp3-1b_top5_erros.csv
```

- **Análise do padrão de falha:** Os 5 maiores desvios (`17,36°` a `19,42°`) concentram-se em curvas extremas (`±0,94` a `±1,00`) e cenas com sombras intensas/oclusão da borda da pista, onde a perda quadrática `MSE` tende a subestimar picos raros puxando predições incertas em direção à média.

![Curvas de Treino Dave-2](tp3-1b_curvas_treino.png)
![Top 5 Maiores Erros](tp3-1b_5_maiores_erros.png)

---

## 3. Exercício 2 — Otimização de Redes Neurais com Regularização

### 3.1 Item A: Estudo de Ablação de Regularização (`ex2a.py`)
- **Decisões técnicas:** Estudo controlado `2×2` sobre a mesma arquitetura CNN (`16/32/48` filtros + `GlobalAveragePooling2D` + `Dense(64)`) em `traffic_scenes` (`5` classes: `highway`, `intersection`, `parking`, `school_zone`, `construction`), treinada por até 30 épocas com `EarlyStopping(patience=8, restore_best_weights=True)`. A variante vencedora é escolhida estritamente pelo conjunto de validação (`min_val_loss`) e exportada em `tp3-2a_melhor_variante.json` para o Item B.
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\tp3> python ex2a.py --auto
=== TP3 - Exercicio 2A: Ablacao Controlada de Regularizacao (5 Cenas de Trafego) ===
Dataset traffic_scenes : Treino=240 (c/ aug) | Val=20 | Teste=20

Variante                   | Pico Val Acc |  Teste Acc | Epoca Conv. | Gap T-V (pp) | Min Val Loss
------------------------------------------------------------------------------------------------
1. Baseline (sem reg.)     |       75.00% |     70.00% |          19 |      +26.25 |       0.7640
2. Dropout (0.5)           |       80.00% |     70.00% |          21 |      +11.67 |       0.6041
3. BatchNormalization      |       60.00% |     65.00% |           5 |      +30.00 |       0.9272
4. Dropout + BatchNorm     |       85.00% |     80.00% |          27 |      +13.33 |       0.3645

Melhor variante (criterio validacao): 4. Dropout + BatchNorm (Min Val Loss=0.3645, Teste=80.00%)

Arquivos salvos: tp3-2a_comparacao_val_loss.png, tp3-2a_ablacao.csv, tp3-2a_melhor_variante.json
```

- **Conclusão:** `Dropout (0.5) + BatchNormalization` obteve a melhor generalização em todas as métricas principais: menor `val_loss` (`0,3645`), maior pico de validação (`85,00%`), maior acurácia de teste (`80,00%`) e redução do gap treino-validação para metade do baseline (`+13,33 pp` vs `+26,25 pp`).

![Ablacao Val Loss](tp3-2a_comparacao_val_loss.png)

### 3.2 Item B: Learning Rate Scheduling e Warm Restarts (`ex2b.py`)
- **Decisões técnicas:** Carregou automaticamente a variante vencedora do Item A (`4. Dropout + BatchNorm`) e comparou `Decaimento Exponencial`, `ReduceLROnPlateau` e `CosineDecayRestarts` por 30 épocas, preservando os melhores pesos de validação.
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\tp3> python ex2b.py --auto
=== TP3 - Exercicio 2B: Comparacao de Learning Rate Scheduling ===
Variante base (melhor do Ex 2A): 4. Dropout + BatchNorm (Dropout=True, BatchNorm=True)

Estrategia                    |  Tempo (s) | Pico Val Acc |  Teste Acc | Min Val Loss
-------------------------------------------------------------------------------------
Decaimento Exponencial        |      11.27 |       80.00% |     75.00% |       0.6654
ReduceLROnPlateau             |      10.96 |       80.00% |     80.00% |       0.6057
Cosine Annealing (Restarts)   |      10.86 |       80.00% |     70.00% |       0.7078

Arquivos salvos: tp3-2b_lr_schedules.png, tp3-2b_resultados.csv
```

- **Efeito dos warm restarts no Cosine Annealing:** Ao reiniciar periodicamente a taxa de aprendizado para um pico elevado e decaí-la suavemente ao longo de uma curva cosseno, o otimizador recebe energia cinética para escapar de mínimos locais rasos ou regiões de sela, explorando bacias de perda mais largas. Neste conjunto compacto, `ReduceLROnPlateau` atingiu `80,00%` no teste (`val_loss = 0,6057`) reduzindo o LR apenas em estagnação.

![LR Schedules](tp3-2b_lr_schedules.png)

---

## 4. Exercício 3 — Behavioral Cloning e DAgger no MetaDrive

### 4.1 Item A: Coleta em Rotas Aleatórias com Tráfego, Detecções da Câmera e Behavioral Cloning (`ex3a.py`)
- **Decisões técnicas:** Coleta de `2.000` pares `(frame BGR 66x160x3, [steering, throttle])` com o agente perito PPO em **rotas procedurais aleatórias (`map=4`) com tráfego ativo (`traffic_density=0.22`, média de `27,6` carros por episódio)**, split por episódio inteiro, espelhamento horizontal no treino (`3.200` amostras) e avaliação em resolução `480×288` do modelo carregado (`tp3-3a_bc_model.keras`) em 5 episódios (`seeds 101..105`). O feed da câmera frontal exibe em tempo real **o que a câmera detectou**: veículos/obstáculos com caixas delimitadoras e confianças (`YOLOv8n`), segmentos de faixas da via (`HLS + Canny + HoughLinesP`) e vetor de steering predito pela CNN, acompanhado do layout da rota visto de cima (`top_down`).
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\tp3> python ex3a.py --auto
=== TP3 - Exercicio 3A: Behavioral Cloning no MetaDrive ===
Ambiente MetaDrive     : Rotas procedurais aleatorias (map=4) | traffic_density=0.22 (~27.6 carros/ep)
Dataset coletado       : 2000 pares originais (3200 treino c/ flip) | Epocas=22
Melhor Val Loss (MSE)  : 0.06434
Deteccoes da Camera    : 380 veiculos (YOLOv8n) em 126 frames | Media faixas/frame: 15.1

Politica                   | Dist. Media (m) | Total Colisoes | Perm. Faixa (%)
--------------------------------------------------------------------------------
Aleatoria                  |           23.77 |              0 |         100.00%
Behavioral Cloning (CNN)   |           93.67 |             23 |         100.00%
Perito (PPO)               |          208.65 |             19 |         100.00%

Arquivos salvos: tp3-3a_comparacao_5_episodios.csv, tp3-3a_feed_bc.png, tp3-3a_layout_rotas_topdown.png, tp3-3a_rollout_bc.mp4
```

![Feed Camera com Deteccoes Ex 3A](tp3-3a_feed_bc.png)
![Layout Rotas Aleatorias Top-Down Ex 3A](tp3-3a_layout_rotas_topdown.png)

### 4.2 Item B: Distribution Shift, Detecções da Câmera e DAgger em Rotas com Curvas e Tráfego (`ex3b.py`)
- **Decisões técnicas:** Modelo treinado exclusivamente em pista reta (`map="SSSSSS"`, `1.200` steps) com tráfego (`traffic_density=0.12`, média `~12,9` carros/ep) em resolução `480×288` e avaliado em 5 rotas procedurais aleatórias com curvas e tráfego (`map="CSCC"`). No DAgger simplificado (mistura $\beta=0,50$ Ross et al.), coletou-se `600` estados críticos de alto erro (total `1.800` amostras sem flip horizontal para preservar a mão direita) e retreinou-se por exatamente `5` épocas preservando os melhores pesos de validação. O painel `tp3-3b_feed_camera_deteccoes.png` mostra os veículos e faixas detectados pela câmera junto às setas de steering do BC (verde) vs Perito (magenta).
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\tp3> python ex3b.py --auto
=== TP3 - Exercicio 3B: Distribution Shift e DAgger Simplificado ===
Ambiente MetaDrive         : Reta (SSSSSS) -> Curvas Aleatorias (CSCC) | traffic_density=0.12 (~12.9 carros/ep)
Amostras pista reta        : 1200 | Estados criticos agregados (DAgger): 600 (total=1800)
Erro rollout curvas (antes): MAE=0.0791 (Top 60% criticos = 0.0921)

Cenario / Politica               | Dist. Media (m) | Total Colisoes | Perm. Faixa (%) |  MAE Steer
--------------------------------------------------------------------------------------------------
BC (Treino Reta -> Aval Reta)    |          100.08 |              0 |         100.00% |     0.0848
BC Antes DAgger (Curvas Aleat.)  |           57.11 |              1 |         100.00% |     0.0937
BC Apos DAgger (Curvas Aleat.)   |           69.05 |              0 |         100.00% |     0.1139

Arquivos salvos: tp3-3b_dagger_evolucao.png, tp3-3b_layout_rotas_topdown.png, tp3-3b_feed_camera_deteccoes.png, tp3-3b_dagger_comparacao.csv
```

- **Discussão (Distribution Shift e Motivação para RL):** Ao transferir o agente treinado apenas em retas para curvas procedurais com tráfego, a distância média caiu `-42,9%` (`100,08 m -> 57,11 m`, com `1` colisão), evidenciando o *distribution shift* em malha fechada (erro composto `O(T^2)` fora da distribuição de treino). Após 1 rodada de DAgger (5 épocas), a distância média nas curvas cresceu `+20,9%` (`57,11 m -> 69,05 m`) zerando as colisões (`1 -> 0`). Ainda assim, a dependência de um perito online e a ausência de otimização de recompensas de longo prazo motivam o **Aprendizado por Reforço (RL)** para políticas robustas de recuperação e navegação em tráfego.

![Feed Camera com Deteccoes Ex 3B](tp3-3b_feed_camera_deteccoes.png)
![Evolucao DAgger](tp3-3b_dagger_evolucao.png)
![Layout Rotas Top-Down Ex 3B](tp3-3b_layout_rotas_topdown.png)

---

## 5. Exercício 4 — Planejamento de Trajetória e Controle PID em `highway-env`

### 5.1 Item A: Sintonia PID para Lane Keeping (`ex4a.py`)
- **Decisões técnicas:** Dois controladores `simple-pid` independentes em `highway-v0` (`ContinuousAction`): PID lateral (com `output_limits=(-0.8, 0.8)` atuando como anti-windup por clamping) e PID longitudinal (`velocidade_alvo=22,0 m/s`). Três sintonias documentadas (Conservador, Equilibrado, Subamortecido) e validação em 3 episódios de 200 steps com perturbações iniciais distintas (`0,50 m/+1,5°`, `0,65 m/-2,0°`, `0,85 m/+2,5°`).
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\tp3> python ex4a.py --auto
=== TP3 - Exercicio 4A: Controle PID de Manutencao de Faixa (highway-v0) ===

1. Comparacao de Sintonias (Kp, Ki, Kd):
Configuracao                        |   MAE (m) |   Max (m) |    DP (m) |    Escore
----------------------------------------------------------------------------------
Conservador (0.04, 0.000, 0.02)     |    0.0153 |    0.7110 |    0.0870 |    0.0639
Equilibrado (0.14, 0.002, 0.06)     |    0.0112 |    0.6500 |    0.0575 |    0.0523
Subamortecido (0.24, 0.004, 0.02)   |    0.0172 |    0.6500 |    0.0705 |    0.0602

Melhor sintonia selecionada: Equilibrado (0.14, 0.002, 0.06)

2. Avaliacao em 3 Episodios de 200 Steps:
Ep   |    Perturb. | Steps | Desvio Medio (m) | Desvio Max (m) |   DP (m) | Vel (m/s) | Colisao
------------------------------------------------------------------------------------------------
1    | 0.50m/+1.5° |   200 |           0.0086 |         0.5000 |   0.0441 |     21.99 |       0
2    | 0.65m/-2.0° |   200 |           0.0079 |         0.6500 |   0.0485 |     21.99 |       0
3    | 0.85m/+2.5° |   200 |           0.0145 |         0.8500 |   0.0748 |     21.99 |       0

Arquivos salvos: tp3-4a_sintonia_pid.png, tp3-4a_episodios.csv
```

- **Integral Wind-up:** Ocorre quando o atuador satura enquanto o erro persiste, acumulando termo integral excessivo e gerando *overshoot* severo. Previne-se via `output_limits` (clamping no `simple-pid`), integração condicional ou *back-calculation*.

![Sintonia PID](tp3-4a_sintonia_pid.png)

### 5.2 Item B: Mudança de Faixa por Spline Cúbica em Tráfego (`ex4b.py`)
- **Decisões técnicas:** Interpolação `scipy.interpolate.CubicSpline` de `70 m` com condições de contorno `bc_type=((1, m0), (1, m1))` garantindo continuidade `C1` de heading entre Faixa 1 e Faixa 2, rastreada por controlador acoplado de erro lateral + heading (`lookahead = 4,0 m`) em cenário com `3` veículos de tráfego.
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\tp3> python ex4b.py --auto
=== TP3 - Exercicio 4B: Planejamento por Spline Cubica e Seguimento em Trafego ===
Trafego no ambiente       : 3 veiculos | Faixa 1 -> Faixa 2
Tempo da manobra          : 3.40 s (concluiu=True)
Desvio maximo da spline   : 0.3080 m
Desvio medio da spline    : 0.1909 m
Erro medio de heading     : 0.716 graus
Numero de infracoes       : 0 (colisao=False, fora_pista_steps=0)

Arquivos salvos: tp3-4b_trajetoria_2d.png, tp3-4b_manobra.csv
```

- **Limitações do planejamento local sem predição de agentes:** A spline cúbica é calculada de forma geométrica e estática sem estimar a trajetória futura nem mudanças bruscas de velocidade/faixa dos veículos vizinhos. Em cenários reais densos, o planejador local precisa integrar predição de intenção, checagem dinâmica de *gap* / *Time-to-Collision (TTC)* e replanejamento contínuo (ex.: *Frenet Optimal Trajectory* ou *MPC*).

![Trajetoria 2D Spline](tp3-4b_trajetoria_2d.png)
