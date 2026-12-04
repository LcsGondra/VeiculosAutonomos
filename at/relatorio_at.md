# Relatório Técnico — Assessment (AT): Níveis SAE, SLAM, Aprendizado por Reforço e Arquitetura SAE L4 (DR4)

**Aluno:** Lucas Dias de Gondra (`lucas.gondra@al.infnet.edu.br`)  
**Disciplina:** Veículos Autônomos (DR4) — Instituto Infnet  
**Repositório:** https://github.com/LcsGondra/VeiculosAutonomos/tree/main/at  

---

## 1. Instalação dos Ambientes e Execução dos Scripts (Windows PowerShell)

Todos os scripts do diretório `at/` são **100% autocontidos e reprodutíveis**, sem dependência de arquivos externos ausentes. Os pesos `yolov8n.pt` são baixados automaticamente pela biblioteca `ultralytics` na primeira execução e os assets do MetaDrive são instalados via `metadrive.pull_asset`.

```powershell
# 1. Acessar o diretorio do AT e instalar dependencias (highway-env, MetaDrive, Stable Baselines3)
cd VeiculosAutonomos\at
python -m pip install --user -r requirements.txt
python -m metadrive.pull_asset

# 2. Execucao sequencial de todos os exercicios (--auto salva figuras/CSVs sem bloquear)
python ex1a.py --auto
python ex1b.py --auto
python ex2a.py --auto
python ex2b.py --auto
python ex3a.py --auto
python ex3b.py --auto
python ex4a.py --auto

# 3. Geracao do notebook com diagrama de blocos e auditoria automatizada de consistencia
python gerar_notebook_diagrama.py
python validar_consistencia.py
```

---

## 2. Exercício 1 — Níveis SAE e Arquitetura Percepção, Planejamento e Decisão

### 2.1 Item A: Simulador FSM SAE L2 e L3 no `highway-env` (`ex1a.py`)

- **Níveis SAE J3016 (L0 a L5) e diferença crítica entre L2, L3 e L4:**
  - **L0 (Sem Automação):** humano executa integralmente controle lateral, longitudinal e monitoramento de objetos/eventos (OEDR).
  - **L1 (Assistência ao Condutor):** sistema controla apenas um eixo (LKA **ou** ACC); humano controla o outro eixo e todo o OEDR.
  - **L2 (Automação Parcial):** sistema combina LKA **e** ACC simultaneamente, mas o condutor humano permanece legalmente responsável pelo monitoramento contínuo da via e pela intervenção imediata.
  - **L3 (Automação Condicional):** dentro do ODD, o sistema assume a DDT e o OEDR; o humano pode desviar a atenção, mas deve permanecer *fallback-ready* para reassumir o veículo quando o sistema solicitar retomada (*takeover request*). **A transição L2 → L3 é crítica** porque inverte a responsabilidade jurídica durante a condução ativa (do motorista para o fabricante/sistema sob normas como UNECE R157) e introduz o risco de segurança *out-of-the-loop* durante a janela de *handover*, exigindo redundância computacional e monitoramento do condutor (DMS).
  - **L4 (Alta Automação):** dentro do ODD, o próprio sistema executa também o fallback autônomo até uma **Condição de Risco Mínimo (MRM)** sem depender de intervenção humana.
  - **L5 (Automação Plena):** igual ao L4 sem restrição de ODD.
- **Enquadramento e decisões técnicas:** O modo **L2** implementado em `ex1a.py` combina LKA + ACC via `simple-pid` (adaptado da sintonia do TP3) + frenagem de emergência reativa (AEB), sem ultrapassagem autônoma. O modo **L3** estende a FSM com os estados exatos **`SEGUIR_FAIXA`**, **`ULTRAPASSAR`**, **`FREAR_EMERGÊNCIA`** e **`PARADO`**, iniciando mudança de faixa automática quando o líder está abaixo da velocidade mínima (`18,0 m/s`) e há lacuna segura na faixa adjacente, e acionando `FREAR_EMERGÊNCIA → PARADO` quando não há faixa livre diante de obstáculo súbito.
- **Saída real de terminal (500 steps em cada modo):**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\at> python ex1a.py --auto
=== AT - Exercicio 1A: Simulador FSM SAE L2/L3 no highway-env (500 steps) ===
[FSM][L2] step=140 | SEGUIR_FAIXA -> FREAR_EMERGÊNCIA (dist=18.5m, v_rel=11.1m/s, TTC=1.67s)
[FSM][L2] step=151 | FREAR_EMERGÊNCIA -> PARADO (velocidade < 0.55 m/s apos frenagem de emergencia)
[FSM][L2] step=168 | PARADO -> SEGUIR_FAIXA (corredor frontal liberado apos parada segura)
[FSM][L3] step=015 | SEGUIR_FAIXA -> ULTRAPASSAR (v_lider=11.0m/s < 18.0m/s; faixa 0 livre (f=286m))
[FSM][L3] step=044 | ULTRAPASSAR -> SEGUIR_FAIXA (ultrapassagem concluida na faixa 0)
[FSM][L3] step=208 | SEGUIR_FAIXA -> ULTRAPASSAR (v_lider=10.0m/s < 18.0m/s; faixa 1 livre (f=infm))
[FSM][L3] step=238 | ULTRAPASSAR -> SEGUIR_FAIXA (ultrapassagem concluida na faixa 1)
[FSM][L3] step=330 | SEGUIR_FAIXA -> FREAR_EMERGÊNCIA (dist=74.6m, v_rel=25.0m/s, TTC=2.98s)
[FSM][L3] step=355 | FREAR_EMERGÊNCIA -> PARADO (velocidade < 0.55 m/s apos frenagem de emergencia)
[FSM][L3] step=372 | PARADO -> SEGUIR_FAIXA (corredor frontal liberado apos parada segura)

Modo | Steps | Transicoes | Vel. Media (m/s) | Ultrapassagens | Colisoes | Estados Visitados
----------------------------------------------------------------------------------------------
L2   |   500 |          3 |            18.76 |              0 |        0 | FREAR_EMERGÊNCIA, PARADO, SEGUIR_FAIXA
L3   |   500 |          7 |            21.38 |              2 |        0 | FREAR_EMERGÊNCIA, PARADO, SEGUIR_FAIXA, ULTRAPASSAR

Arquivos salvos: at-1a_gantt_estados.png, at-1a_feed_fsm.png, at-1a_steps_500.csv, at-1a_transicoes_500.csv
```

![Diagrama de Gantt L2 vs L3](at-1a_gantt_estados.png)
![Feed do highway-env com FSM Ativa](at-1a_feed_fsm.png)

### 2.2 Item B: Arquitetura Modular Percepção–Planejamento–Execução no MetaDrive (`ex1b.py`)

- **Decisões técnicas:** Integração em malha fechada por **3 episódios de 300 steps** em rotas procedurais aleatórias com tráfego (`map=4`, `traffic_density=0.14`, seeds `101..103`), unindo:
  1. **Percepção de faixas (TP1 Q3):** homografia *Bird's Eye View* (BEV), segmentação `HLS + Sobel X`, `Canny + HoughLinesP` e ajuste polinomial calculando **desvio lateral em metros** (`0,285 m` médio, `90,3%` de detecção válida) e **raio de curvatura em metros** (`309,9 m` mediano) a cada frame.
  2. **Detecção de obstáculos (TP2 Q4):** `YOLOv8n` (`imgsz=480`) avaliando risco visual por corredor frontal, base e área relativa da caixa 2D (sem converter caixa 2D monocular em distância métrica).
  3. **Fluxo óptico (TP2 Q3b):** keypoints **Shi-Tomasi** rastreados por **Lucas-Kanade piramidal**, desenhando **vetores de deslocamento** na imagem, estimando velocidade ego por calibração linear (`MAE 1,20–1,46 m/s`) e fornecendo base para estimativa de velocidade relativa/TTC de obstáculos via divergência radial em relação ao foco de expansão ($u = \frac{f_x}{Z}V_x - \frac{x-c_x}{Z}V_z$).
  4. **Planejamento e Execução (TP3 Q4):** `CubicSpline` `C¹` para mudança suave de faixa (acionada por detecção YOLO frontal nos Episódios 1 e 3) e controlador `PID` lateral/longitudinal (`simple-pid`).
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\at> python ex1b.py --auto
=== AT - Exercicio 1B: Arquitetura Modular no MetaDrive (3 episodios x 300 steps) ===

Ep | Seed | Steps | Dist (m) | Colisoes | Lat Total (ms) | YOLO (ms) | Faixas (ms) | LK (ms) | Desvio BEV (m)
--------------------------------------------------------------------------------------------------------------
 1 |  101 |   300 |   172.13 |        0 |          42.09 |     10.05 |        8.74 |    3.80 |          0.259
 2 |  102 |   300 |   221.15 |        0 |          36.63 |      9.85 |        7.16 |    3.91 |          0.288
 3 |  103 |   300 |   208.74 |        0 |          37.69 |     10.12 |        8.00 |    3.56 |          0.309

Resumo 3 episodios : Distancia media=200.67 m | Taxa colisao=0.0% | Latencia media=38.81 ms (25.77 FPS)
Gargalo do agente  : YOLOv8n (10.00 ms = 45.3% do agente)
Arquivos salvos: at-1b_episodios.csv, at-1b_steps_latencia.csv, at-1b_latencia_modulos.png, at-1b_percepcao_integrada.png, at-1b_diagrama_blocos.png
```

- **Análise do gargalo de latência:** Excluindo o passo físico do simulador (`16,30 ms`), o processamento total do agente consumiu `22,10 ms/step` (pipeline completo `38,81 ms`, `p95 = 43,55 ms`, `25,77 FPS`). O módulo gargalo é claramente o **`YOLOv8n` (`10,00 ms` = `45,3%` do agente)**, seguido pelas faixas BEV (`7,97 ms`), fluxo óptico LK (`3,75 ms`), spline cúbica (`0,36 ms`) e controle PID (`0,02 ms`). O diagrama de blocos interativo e as tabelas completas também estão disponíveis em `at_notebook_diagrama.ipynb`.

![Diagrama de Blocos Ex 1B](at-1b_diagrama_blocos.png)
![Latencia por Modulo Ex 1B](at-1b_latencia_modulos.png)
![Percepcao Integrada e Top-Down Ex 1B](at-1b_percepcao_integrada.png)

---

## 3. Exercício 2 — Mapeamento e Localização com LiDAR e SLAM

### 3.1 Item A: LiDAR 2D 360° ($\sigma = 0,05\text{ m}$) e Odometria por ICP (`ex2a.py`)

- **Decisões técnicas:** Simulador LiDAR 2D por *raycasting* analítico de **360° com 360 raios** (`1°/raio`) e ruído gaussiano `σ = 0,05 m` ao longo de **50 scans** (`7,107 m` de trajetória ground truth) em recinto estruturado com paredes e 8 pilares cilíndricos. O registro de scans consecutivos utiliza **ICP ponto-a-ponto 2D resolvido por SVD** em NumPy, compondo as transformações relativas `[dx, dy, dtheta]` para construir o mapa 2D acumulado e medir o drift contra o ground truth.
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\at> python ex2a.py --auto
=== AT - Exercicio 2A: LiDAR 2D 360 graus (sigma=0.05 m) e Odometria ICP (50 scans) ===
Scans simulados             : 50 (360 raios/scan, 360 graus, sigma=0.05 m)
Comprimento trajeto GT      : 7.107 m
RMSE medio de registro ICP  : 0.0965 m | Fitness medio: 99.93%
Erro medio de posicao (ICP) : 0.1795 m | RMSE trajetoria: 0.2059 m
Erro maximo de posicao (ICP): 0.3544 m | Erro medio heading: 1.71 graus
Drift acumulado final (ICP) : 0.2163 m (3.04% da distancia percorrida)
Pose final GT vs ICP        : GT=(6.860, 0.934) | ICP=(7.036, 0.807)

Arquivos salvos: at-2a_mapa_icp_drift.png, at-2a_icp_metricas.csv, at-2a_scans_lidar.npz
```

![Mapa 2D Acumulado ICP e Drift](at-2a_mapa_icp_drift.png)

### 3.2 Item B: EKF-SLAM 2D com Landmarks, Elipses de Covariância e Discussão Graph-SLAM (`ex2b.py`)

- **Decisões técnicas:** Carrega os exatos 50 scans salvos em `at-2a_scans_lidar.npz`, segmenta os retornos circulares por ajuste de mínimos quadrados para detectar os 8 landmarks, associa observações por distância euclidiana mínima (`gate = 0,85 m`) e executa **EKF-SLAM 2D** completo (estado conjunto pose + landmarks `dim = 19`, atualização da matriz de covariância `P` na forma de Joseph e desenho das elipses de incerteza `2σ`).
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\at> python ex2b.py --auto
=== AT - Exercicio 2B: EKF-SLAM 2D com Landmarks e Elipses de Covariancia ===
Landmarks mapeados no EKF   : 8 (reais=8) | Erro medio mapa=0.0924 m
Erro medio (ICP -> EKF)     : 0.1795 m -> 0.0364 m (reducao de 79.74%)
RMSE trajeto (ICP -> EKF)   : 0.2059 m -> 0.0408 m (reducao de 80.18%)
Erro final (ICP -> EKF)     : 0.2163 m -> 0.0778 m (reducao de 64.03%)
Dimensao final covariancia P: 19x19 | Incerteza final pose=0.1636 m

Arquivos salvos: at-2b_ekf_slam_elipses.png, at-2b_erro_ekf_vs_icp.png, at-2b_ekf_metricas.csv
```

- **Limitações do EKF-SLAM e papel do Graph-SLAM:** O EKF-SLAM mantém uma matriz densa de covariância `(3 + 2N) × (3 + 2N)` contendo todas as correlações cruzadas entre landmarks, implicando complexidade quadrática $O(N^2)$ em tempo e memória a cada atualização — inviável em ambientes urbanos ou campi com milhares de landmarks. Além disso, erros de linearização das Jacobianas ficam congelados após cada passo, causando inconsistência estatística em grandes fechamentos de loop. O **Graph-SLAM** resolve ambos os problemas modelando poses e landmarks como nós de um grafo esparso conectados por arestas de medição/odometria/loop closure: sua matriz de informação (Hessiana) é esparsa, permitindo otimização global não-linear iterativa em custo quase linear $O(N)$ (via solucionadores como g2o, GTSAM ou Ceres) e rejeição de associações falsas por núcleos robustos (Huber/Cauchy).

![EKF-SLAM Landmarks e Elipses de Covariancia](at-2b_ekf_slam_elipses.png)
![Comparacao de Erro ICP vs EKF-SLAM](at-2b_erro_ekf_vs_icp.png)

---

## 4. Exercício 3 — Aprendizado por Reforço (Stable Baselines3) vs BC e PID em `highway-env`

### 4.1 Item A: Treinamento PPO vs DQN por 100.000 Steps (`ex3a.py`)

- **Decisões técnicas:** Ambiente `highway-v0` com observação cinemática dos **5 veículos mais próximos** (`5 × 5`) e espaço de ação discreto de **5 ações** (`DiscreteMetaAction`). Treinaram-se **PPO (`100.000` steps)** e **DQN (`100.000` steps)** com `EvalCallback` (checkpoints a cada `5.000` steps) em `SubprocVecEnv(n_envs=8)` e `gamma=0.85`, avaliando os melhores modelos em **20 episódios determinísticos** (`seeds 200..219`).
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\at> python ex3a.py --auto
=== AT - Exercicio 3A: RL PPO vs DQN em highway-v0 (100000 steps, n_envs=8) ===

Algoritmo | Recompensa Media (20 eps) | Vel. Media (m/s) | Colisoes (%) | Conclusao (%) | Tempo (s) | Conv. 90% (steps)
--------------------------------------------------------------------------------------------------------------------------
PPO       |     20.572 +- 5.634       |            22.15 |         20.0 |          80.0 |    266.79 |             75000
DQN       |     14.115 +- 7.013       |            24.68 |         65.0 |          35.0 |    230.06 |             15000

Melhor desempenho final : PPO | Convergencia mais rapida (90% ganho): DQN
Arquivos salvos: at-3a_curvas_ppo_dqn.png, at-3a_avaliacao_20eps.csv, at-3a_ppo_best.zip, at-3a_dqn_best.zip
```

- **Conclusão sobre convergência:** O **DQN** atingiu 90% de seu pico mais cedo (**`15.000` steps**, pico `19,452`) devido à reutilização off-policy no *replay buffer*, mas adotou comportamento mais agressivo (`24,68 m/s`, `65,0%` colisões) com maior oscilação entre avaliações. O **PPO** convergiu de forma mais suave e estável (`75.000` steps, pico eval `24,752`), alcançando recompensa média muito superior (**`20,572` vs `14,115`**) e reduzindo a taxa de colisões em mais de três vezes (**`20,0%` vs `65,0%`**).

![Curvas PPO vs DQN 100k](at-3a_curvas_ppo_dqn.png)

### 4.2 Item B: Comparação Unificada PID vs BC vs RL e Fine-Tuning BC → RL (+50.000 Steps) (`ex3b.py`)

- **Decisões técnicas:** Para atender integralmente o enunciado e as rubricas cumulativas, compararam-se no **mesmo benchmark de 20 episódios (`highway-v0`, seeds `200..219`)** os quatro paradigmas: (1) controlador clássico **PID + Regras**, (2) **Behavioral Cloning (BC)** (MLP `25 → 64 → 64 → 5` treinada sobre `2.790` transições peritas, `89,50%` de acurácia em validação), (3) melhor agente **RL do Ex 3A (`PPO 100k`)** e (4) **Fine-tuning BC → RL** (copiando exatamente os pesos treinados do BC para `policy_net` e `action_net` do PPO — verificado no passo 0 com recompensa idêntica `18,990` — e continuando o treinamento por **+50.000 steps**). Como continuidade experimental direta do **TP3**, recorda-se que no MetaDrive o BC puro treinado em retas sofreu *distribution shift* severo em curvas (`100,08 m → 57,11 m`, `1` colisão), mitigado pelo DAgger simplificado (`+20,9%` para `69,05 m`, `0` colisões), enquanto o controlador PID (`0,14 / 0,002 / 0,06`) obteve `MAE = 0,0112 m` e a spline cúbica `0,3080 m` de desvio máximo.
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\at> python ex3b.py --auto
=== AT - Exercicio 3B: Comparacao PID vs BC vs RL (PPO - Ex 3A) + Fine-Tuning BC->RL (50000 steps) ===
Dataset BC coletado : 2790 transicoes | Acuracia validacao BC: 89.50% | Tempo treino BC: 0.30 s
Verificacao init PPO: recompensa passo 0 = 18.990 (BC=18.990)

Abordagem           | Recompensa | Colisoes (%) | Vel. Media (m/s) | Conclusao (%) | Tempo (s) | Complexidade
----------------------------------------------------------------------------------------------------------------------------
PID (Classico)      |     23.594 |          0.0 |            23.62 |         100.0 |      0.00 | Baixa (ganhos analiticos + regras)
BC (Imitacao)       |     18.990 |         30.0 |            22.40 |          70.0 |     30.81 | Media (dataset perito + MLP)
RL (PPO - Ex 3A)    |     20.572 |         20.0 |            22.15 |          80.0 |    266.79 | Alta (interacao 100k + sintonia RL)
BC -> RL (PPO +50k) |     19.573 |         25.0 |            22.75 |          75.0 |    163.26 | Alta (pre-treino BC + PPO 50k)

Ganho Fine-Tuning BC -> RL (+50000 steps): Recompensa +0.583 | Colisoes -5.0 pp
Arquivos salvos: at-3b_finetuning_bc_rl.png, at-3b_comparacao_bc_pid_rl.csv, at-3b_bc_rl_best.zip
```

- **Análise dos resultados e cenários de aplicação:** O fine-tuning **BC → RL** confirmou ganho consistente sobre o BC puro (**`+0,583`** de recompensa, **`-5,0 pp`** de colisões, **`+5,0 pp`** de conclusão de rota e maior velocidade média `22,75 m/s`), gastando `39%` menos tempo total (`163,26 s`) do que treinar PPO do zero (`266,79 s`). Em sistemas reais: **PID** é indispensável na malha determinística de baixo nível (`0,0%` colisões, `100,0%` conclusão e certificabilidade ISO 26262); **BC** é ideal para *bootstrap* rápido com dados de frotas humanas; **RL** se destaca em negociação de tráfego estocástico sem regras exaustivas; e **BC → RL** é a arquitetura híbrida preferencial para iniciar a exploração em região segura e superar o *distribution shift*.

![Comparacao PID vs BC vs RL e Fine-Tuning BC->RL](at-3b_finetuning_bc_rl.png)

### 4.3 Continuidade Experimental DR4 (Evidências Consolidadas do TP3 — BC/DAgger, 3 Sintonias PID e Spline Cúbica)

Para rastreabilidade completa das competências cumulativas da disciplina (`tp3/ex3b.py`, `tp3/ex4a.py` e `tp3/ex4b.py`), consolidam-se abaixo os resultados experimentais reais que fundamentaram os módulos reutilizados neste AT:

**A) Distribution Shift e Mitigação por DAgger Simplificado no MetaDrive (`tp3/ex3b.py`):**

| Cenário / Política (MetaDrive `SSSSSS` → `CSCC`) | Distância Média (m) | Total Colisões | Permanência na Faixa (%) | MAE Steering |
| :--- | :---: | :---: | :---: | :---: |
| **BC (Treino Reta → Avaliação Reta)** | `100,08` | `0` | `100,00%` | `0,0848` |
| **BC Antes DAgger (Curvas Aleatórias)** | `57,11` (`-42,9%`) | `1` | `100,00%` | `0,0937` |
| **BC Após DAgger (+600 estados críticos, 5 épocas)** | **`69,05` (`+20,9%`)** | **`0`** | **`100,00%`** | `0,1139` |

**B) Sintonia de 3 Conjuntos de Ganhos PID (`tp3/ex4a.py`) e Mudança de Faixa por Spline Cúbica (`tp3/ex4b.py`):**

| Sintonia PID Lateral `(Kp, Ki, Kd)` em `highway-v0` | MAE Lateral (m) | Desvio Máximo (m) | Desvio Padrão (m) | Escore Combinado |
| :--- | :---: | :---: | :---: | :---: |
| **1. Conservador (`0.04, 0.000, 0.02`)** | `0,0153` | `0,7110` | `0,0870` | `0,0639` |
| **2. Equilibrado (`0.14, 0.002, 0.06`) — Selecionado** | **`0,0112`** | **`0,6500`** | **`0,0575`** | **`0,0523`** |
| **3. Subamortecido (`0.24, 0.004, 0.02`)** | `0,0172` | `0,6500` | `0,0705` | `0,0602` |

- **Planejamento de mudança de faixa via `scipy.interpolate.CubicSpline` (`tp3/ex4b.py`, `70 m`, continuidade `C¹` em tráfego):** concluída em `3,40 s`, desvio máximo de **`0,3080 m`**, desvio médio de `0,1909 m`, erro médio de heading de `0,716°` e **`0` infrações** (`colisao=False`).

---

## 5. Exercício 4 — Agente Integrado no MetaDrive e Projeto de Arquitetura SAE L4

### 5.1 Item A: Agente Final Integrado no MetaDrive — 5 Episódios × 500 Steps + Vídeo (`ex4a.py`)

- **Decisões técnicas:** Loop fechado completo no MetaDrive em 5 rotas procedurais aleatórias distintas (`map=4`, `traffic_density=0.10`, seeds `201..205`) integrando:
  1. **YOLOv8n** (`1.753` detecções acumuladas usando **proxy visual 2D** `cx, bottom, area` — sem converter caixa 2D monocular em metros);
  2. **Detector de faixas BEV (TP1)** (`0,454 m` de desvio médio);
  3. **FSM de 3 estados (`SEGUIR_FAIXA`, `ULTRAPASSAR`, `FREAR`)** com prioridade absoluta a pedestres, conflitos transversais em interseções/rotatórias, frenagem por **perda persistente de faixa** (`≥ 8` frames), histerese de retomada e frenagem anti-ré (`throttle = 0` quando parado);
  4. **Spline Cúbica `C¹` + PID (`simple-pid`)**, medindo separadamente **FPS do pipeline** (percepção + FSM + PID) e **FPS do loop fechado** (incluindo `env.step`), salvando `at-4a_metricas_5eps.csv`, `at-4a_steps_metricas.csv` (2.500 steps) e o vídeo integral do Episódio 1 (`500` steps completos, `0` colisões, câmera anotada + *top-down*) em `at-4a_agente_episodio.mp4` (`6,54 MB`), além de suporte opcional à gravação de tela desktop via `mss` (`--render --record-screen`).
- **Definição das métricas:** (i) *Taxa de colisão por episódio* = percentual de episódios com ao menos 1 evento de colisão (com *debounce* de 15 steps para não contar flags persistentes de um mesmo contato como múltiplos impactos); (ii) *Tempo dentro da faixa (%)* = fração de steps com o veículo na pista e `|lat_geo_m| ≤ 2,1 m`.
- **Saída real de terminal:**

```text
PS C:\Users\Lucas\Documents\codes\BlocoRobotica\VeiculosAutonomos\at> python ex4a.py --auto
=== AT - Exercicio 4A: Agente Final Integrado no MetaDrive (5 eps x 500 steps) ===

Ep | Seed | Steps | FPS Pipe | FPS Loop | Col. | Dist (m) | Na Faixa (%) | YOLO Det. | Seg/Ult/Fre (%)
--------------------------------------------------------------------------------------------------------
 1 |  201 |   500 |    58.54 |    33.78 |    0 |   349.33 |        92.80 |       362 |  91.2/ 7.6/ 1.2
 2 |  202 |   500 |    61.38 |    42.48 |    2 |   203.93 |        50.40 |        90 |  72.6/ 8.6/18.8
 3 |  203 |   500 |    59.44 |    35.84 |    0 |   265.95 |        99.00 |       320 |  81.2/ 5.2/13.6
 4 |  204 |   500 |    57.43 |    29.64 |    6 |   305.28 |        72.80 |       723 |  68.6/22.4/ 9.0
 5 |  205 |   500 |    56.68 |    37.03 |    3 |   339.01 |        73.40 |       258 |  90.8/ 8.0/ 1.2

Resumo 5 episodios : FPS pipeline=58.69 | FPS loop=35.75 | Taxa colisao=60.0% (total=11) | Dist. media=292.70 m | Na faixa=77.68%
Video gravado      : at-4a_agente_episodio.mp4 (6.54 MB, 1 episodio completo = 500 steps)
Arquivos salvos: at-4a_metricas_5eps.csv, at-4a_steps_metricas.csv, at-4a_agente_episodio.mp4, at-4a_painel_deteccoes.png, at-4a_topdown.png, at-4a_metricas_5eps.png
```

- **Análise crítica dos resultados:** O pipeline do agente operou a **`58,69 FPS`** médios (`~17 ms/step` para BEV + YOLOv8n + FSM + PID) e o loop fechado completo manteve **`35,75 FPS`** (ambos acima de `30 FPS`). O agente percorreu em média **`292,70 m`** por episódio, obteve **`0` colisões** nos Episódios 1 (`349,33 m`, `92,80%` na faixa — gravado integralmente em vídeo) e 3 (`265,95 m`, `99,00%` na faixa), e registrou taxa global de `60,0%` de episódios com colisão em cruzamentos/rotatórias com tráfego lateral — evidenciando empiricamente a necessidade de **percepção 360° (LiDAR + radares de canto + fusão)** proposta no Item B.

![Painel Deteccoes Camera Ex 4A](at-4a_painel_deteccoes.png)
![Layout Top-Down Rotas Aleatorias Ex 4A](at-4a_topdown.png)
![Metricas dos 5 Episodios Ex 4A](at-4a_metricas_5eps.png)

### 5.2 Item B: Documento Técnico de Arquitetura SAE L4 (`arquitetura_sae_l4.md`)

- **Escopo entregue:** Arquivo dedicado **`arquitetura_sae_l4.md`** (~`4.700` palavras — quase 5× o mínimo de `1.000` palavras), estruturado exatamente nas **6 seções obrigatórias** e alinhado às referências do curso (Case **CASSI — NCDOT/UNC Charlotte**, normas **ISO 26262 / ISO 21448 SOTIF / ISO/SAE 21434 / UL 4600** e análise **FMEA/FTA**):
  1. **Especificação de Sensores e BOM:** 6 câmeras HDR GMSL2, 1 LiDAR 360° (32 canais) + 2 LiDARs *solid-state* de ponto cego, 5 radares 77 GHz, 2 IMUs 200 Hz e GNSS RTK *dual-antenna* com monitoramento de integridade (custo base US\$ 16.000, contrastado com variante estendida 8× AR0231 + ARS548 de US\$ 28.500–32.300, explicitando exclusão de veículo/compute/instalação/homologação).
  2. **Diagrama de Blocos de Software:** pilha ROS 2 / DDS com módulos de Percepção (`YOLOv8n` + BEV + Kalman/LK; MOG2/KNN restrito à infraestrutura fixa), Localização (Graph-SLAM + IMU + RTK com integridade), Planejamento Global (`A*` sob geofence), Planejamento Local (FSM + BC→RL + Spline `C¹`) e Controle/Segurança.
  3. **Tabela de Técnicas (10 implementações reais de DR2 + DR4):** referencia dados empíricos reais de DR2 e DR4 e compara PID com **Pure Pursuit**, **Stanley** e **MPC**.
  4. **Hardware Embarcado:** NVIDIA Jetson AGX Orin 64GB (`40 W`, protótipo não-certificado isolado do caminho de segurança) + Safety MCU Infineon AURIX TC397 ASIL-D (`5 W`), NVMe industrial em buffer circular com política de privacidade, consumo total `~118 W` e orçamento ponta-a-ponta `p99 ≤ 80–100 ms`.
  5. **3 Cenários Críticos de Falha e MRM:** falha de LiDAR/cegueira óptica, perda simultânea de GNSS/SLAM em trecho coberto e travamento da GPU principal com desconexão fail-operational pelo MCU em `< 50 ms` (validados via FMEA/FTA em HIL; fallback local independente de teleassistência).
  6. **Roadmap em 4 Fases (12 meses — metas propostas):** SIL/HIL (`100` cenários / `10.000 km`), integração veicular/pista fechada (`100%` AEB/MRM + `30 min` contínuos), piloto supervisionado (`1.000 km`, `< 1 disengagement / 100 km`) e operação SAE L4 (`10.000 km`, disponibilidade de localização `≥ 99,9%`).

---

## 6. Auditoria Automatizada de Consistência (`validar_consistencia.py`)

Para eliminar qualquer divergência entre scripts, CSVs, relatório e empacotamento (atendendo diretamente ao feedback dos TPs anteriores), o script `validar_consistencia.py` valida automaticamente: (i) compilação de sintaxe (`py_compile`) e uso exclusivo de comentários `#`; (ii) presença de todos os 40 artefatos obrigatórios; (iii) contagem de palavras e seções obrigatórias de `arquitetura_sae_l4.md`; (iv) validade do esquema do notebook `at_notebook_diagrama.ipynb`; (v) cruzamento numérico 100% exato entre todos os CSVs finais e este relatório; e (vi) limite `< 20 MB` do `.ZIP` final contendo o vídeo do Exercício 4A.
