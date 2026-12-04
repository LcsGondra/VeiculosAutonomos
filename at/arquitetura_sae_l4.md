# Projeto de Arquitetura Completa de Veículo Autônomo Urbano SAE L4 para Campus Universitário

**Disciplina:** Veículos Autônomos (DR4) — Síntese Integrativa DR2 + DR4  
**Avaliação:** Assessment Test (AT) — Exercício 4, Item B  
**Autor:** Lucas Dias de Gondra (`lucas.gondra@al.infnet.edu.br`)  
**Repositório:** https://github.com/LcsGondra/VeiculosAutonomos/tree/main/at  

---

## Sumário Executivo e Definição do ODD (Operational Design Domain)

Este documento técnico especifica a arquitetura completa de hardware, sensores, software, segurança funcional e plano de implantação de um **veículo autônomo elétrico urbano de nível SAE J3016 Nível 4 (Alta Automação)**, concebido como *shuttle* de baixa a média velocidade (capacidade para 6 a 8 passageiros) para circulação contínua no interior de um **campus universitário**.

Diferentemente dos níveis SAE L2 (no qual o condutor supervisiona continuamente a Tarefa Dinâmica de Direção — DDT) e SAE L3 (no qual um humano deve permanecer pronto para assumir o controle mediante alerta de *takeover*), um sistema **SAE L4** assume integralmente a DDT, a Detecção e Resposta a Objetos e Eventos (OEDR) e o **fallback autônomo até uma Condição de Risco Mínimo (MRM — Minimal Risk Condition)** dentro do seu Domínio de Projeto Operacional (ODD), sem exigir intervenção humana em caso de falha ou saída dos limites operacionais.

O ODD do campus universitário é formalmente delimitado pelos seguintes parâmetros operacionais (tomando como referência real de implantação o programa **CASSI — Connected Autonomous Shuttle Supporting Innovation**, conduzido pelo NCDOT em parceria com a UNC Charlotte em ambiente universitário):
- **Ambiente viário e Geofence:** vias internas asfaltadas ou pavimentadas previamente mapeadas em Alta Definição (HD Map) sob **geofence ativa**, largura mínima de faixa de `3,0 m`, inclinação máxima de `10%`, faixas de pedestres elevadas, rotatórias e pontos fixos de embarque/desembarque. Vias públicas externas não mapeadas são bloqueadas no grafo do planejador.
- **Envelope cinemático:** velocidade máxima inicial de **`15 km/h` (`4,17 m/s`)** em fase piloto e zonas compartilhadas com alta densidade de pedestres/ciclistas (prioridade absoluta a usuários vulneráveis), escalando até `25–30 km/h` (`6,94–8,33 m/s`) apenas em corredores segregados após validação de campo, com redução automática para `10–12 km/h` sob baixa visibilidade ou aproximação de travessias.
- **Condições climáticas e luminosas:** operação diurna e noturna sob céu limpo, nublado ou chuva leve validada (`≤ 10 mm/h`). Neblina densa (visibilidade `< 30 m`), alagamentos ou obras não mapeadas configuram saída do ODD, acionando entrada controlada em MRM e notificação à central de telemonitoramento (sem depender de teleassistência para executar o fallback local).

> **Ressalva de escopo e certificação:** o agente implementado em **MetaDrive** (`ex1b.py` e `ex4a.py`) constitui um laboratório acadêmico de integração em malha fechada. Métricas obtidas em simulador **não certificam nem comprovam segurança de um veículo SAE L4 real em operação pública**, que requer *Safety Case* formal (**UL 4600**), verificação e validação (V&V) em HIL/pista fechada e aprovação institucional e regulatória.

As decisões arquiteturais abaixo consolidam evidências empíricas reais obtidas nas disciplinas de **Visão Computacional (DR2)** e **Veículos Autônomos (DR4)**, conectando algoritmos clássicos, redes neurais profundas, SLAM, controle clássico e aprendizado por reforço em uma pilha *fail-operational*.

---

## 1. Especificação de Sensores, Posicionamento, Redundância e Modelo de Custo

A operação SAE L4 em ambiente universitário exige **percepção complementar e fisicamente redundante** (nenhum modo de falha único — como ofuscamento solar, chuva ou superfície pouco texturizada — pode cegar simultaneamente todas as modalidades sensoriais). A arquitetura combina cinco famílias de sensores sincronizados por relógio de precisão **PTP (IEEE 1588)** e barramento **Gigabit Automotive Ethernet / CAN FD**:

### 1.1 Justificativa Técnica por Modalidade Sensorial

1. **Câmeras Automotivas HDR (6 unidades):**
   - **Papel:** percepção semântica rica (pedestres, ciclistas, placas de velocidade, faixas de pedestres, sinalização horizontal e classificação de obstáculos).
   - **Posicionamento:** 2 câmeras frontais (uma grande-angular `120° FOV` para faixas/pedestres próximos e uma teleobjetiva `45° FOV` para placas e veículos até `90 m`), 2 câmeras laterais (`110° FOV` nos retrovisores/colunas B para pontos cegos e cruzamentos) e 2 câmeras traseiras/canto (`120° FOV` para manobras de ré e monitoramento de aproximação).
   - **Calibração:** matriz intrínseca $K$ e coeficientes de distorção Brown-Conrady retificados em tempo real (conforme validado em DR2 AT Ex 1A com erro de reprojeção de `0,0539 px`), acrescidos de calibração extrínseca rígida câmera-LiDAR.

2. **LiDAR 3D Mecânico 360° + LiDARs Solid-State de Ponto Cego (1 + 2 unidades):**
   - **Papel:** geometria métrica 3D direta com precisão centimétrica independente de iluminação ambiente (operação noturna e contraluz solar), sustentando localização SLAM (ICP / Graph-SLAM) e segmentação de obstáculos estáticos e dinâmicos.
   - **Posicionamento:** 1 unidade principal 360° de 32 canais (ex.: classe Hesai XT32 / Velodyne Ultra Puck, alcance útil `100 m`, erro `σ ≤ 0,03 m`, `10–20 Hz`) montada no teto com visão desobstruída de `360°`; complementada por 2 LiDARs *solid-state* de curto alcance (`120° × 70°`, alcance `30 m`) nos cantos dianteiros para eliminar o cone cego próximo ao para-choque (crucial para pedestres e crianças atravessando junto ao veículo).

3. **Radares Automotivos mmWave 77 GHz (1 frontal + 4 de canto = 5 unidades):**
   - **Papel:** medição direta de distância e **velocidade radial instantânea via efeito Doppler**, com robustez superior a câmeras e LiDAR sob chuva, poeira, neblina ou sujeira na lente.
   - **Posicionamento:** 1 radar frontal de médio/longo alcance (`160 m`, integrado também à cadeia independente de frenagem de emergência AEB) e 4 radares de canto (`70 m`, `140° FOV`) cobrindo `360°` para detecção de tráfego cruzado em interseções e saídas de estacionamento do campus.

4. **Unidade de Medição Inercial — IMU 6-DoF Automotiva + Encoders de Roda (2 unidades redundantes):**
   - **Papel:** integração de alta frequência (`200 Hz`) de acelerações lineares e taxas angulares (`roll, pitch, yaw`) para compensar distorção de movimento (*deskewing*) dos scans LiDAR, estabilizar a predição de localização entre frames e sustentar a navegação inercial em trechos cobertos (passarelas e túneis do campus).

5. **Receptor GNSS/GPS Multi-Constelação com Correção RTK e Monitoramento de Integridade (1 unidade dual-antenna):**
   - **Papel:** referência global absoluta (`heading` estático via linha de base entre duas antenas e precisão horizontal de `2–5 cm` em áreas abertas com base RTK instalada no prédio central do campus), usada para inicialização global do mapa e ancoragem de baixo drift.
   - **Monitoramento de integridade:** uma coordenada GNSS sem indicador de integridade é insuficiente em ambiente universitário com edifícios (*urban canyons*). O nó de localização audita continuamente o *fix type* (RTK Fixed vs Float vs Single), a idade das correções diferenciais, o `HDOP`, resíduos de inovação contra a odometria/IMU (para rejeitar **multipercurso**) e verificações de consistência anti-*spoofing*.

### 1.2 Tabela de Especificação e Modelo de Custo do Conjunto Sensorial (BOM)

| Modalidade | Modelo de Referência / Classe | Qtd. | Posicionamento | Frequência / Alcance | Custo Unit. (USD) | Subtotal (USD) |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| **Câmera HDR** | Sony IMX390 / Leopard AR0231 GMSL2 | 6 | 2 frontais, 2 laterais, 2 traseiras | 30 FPS / até 90 m | \$450 | \$2.700 |
| **LiDAR 360° Principal** | Classe Hesai XT32 (32 canais, 360°) | 1 | Torre central no teto | 10–20 Hz / 100 m | \$5.500 | \$5.500 |
| **LiDAR Ponto Cego** | Classe Robosense Bpearl / Solid-State | 2 | Cantos frontais do para-choque | 15 Hz / 30 m | \$1.200 | \$2.400 |
| **Radar 77 GHz Frontal** | Continental ARS408 / classe MRR | 1 | Grade dianteira central | 20 Hz / 160 m | \$900 | \$900 |
| **Radar 77 GHz Canto** | TI AWR2944 / Radar SRR Automotivo | 4 | Quatro cantos do chassi (360°) | 20 Hz / 70 m | \$350 | \$1.400 |
| **IMU 6-DoF Redundante** | Xsens MTi-630R / MEMS Grau Automotivo | 2 | Centro de gravidade do chassi | 200 Hz / ±16 g | \$650 | \$1.300 |
| **GNSS RTK Dual-Antenna**| u-blox ZED-F9P + 2 Antenas Helicoidais | 1 | Teto (eixo longitudinal, base 1,2 m) | 10 Hz / ±0,02 m RTK | \$800 | \$800 |
| **Encoders + Integração** | Encoders ABS + Sincronização PTP/Cablagem | 1 kit | Eixos de tração + chicote GMSL/CAN | 100 Hz | \$1.000 | \$1.000 |
| **TOTAL SENSORIAL (Base)**| **Pilha Completa Redundante SAE L4** | **18 nós** | **Cobertura 360° sem ponto cego** | **Sincronizada PTP** | — | **\$16.000** |

*Análise econômica e transparência de escopo:* A configuração compacta acima (~**\$16.000** em componentes sensoriais) prioriza viabilidade para pilotos universitários; em uma variante estendida de alta redundância de catálogo — com **8 câmeras Leopard Imaging AR0231 GMSL2** (incluindo par estéreo frontal, `~US\$ 3.432`), **1 LiDAR Hesai XT32** (`US\$ 3.500–4.500`), **1 radar 4D Continental ARS548 + 4 radares SRR630** (`~US\$ 13.900`) e conjunto **GNSS/INS Xsens MTi-680 + Septentrio Mosaic-X5** (`~US\$ 4.030`) — o orçamento preliminar sensorial situa-se na faixa de **US\$ 28.500 a US\$ 32.300**. Em ambos os modelos, **a estimativa refere-se apenas ao conjunto de sensores de planejamento e NÃO inclui veículo base, unidade computacional, instalação mecânica/chicotes industriais, impostos nem custos de homologação**.

---

## 2. Diagrama de Blocos da Arquitetura de Software

A arquitetura de software é estruturada sobre **ROS 2 Humble/Jazzy** com middleware **DDS** configurado com perfis de QoS distintos (*Best-Effort* sobre UDP para fluxos sensoriais contínuos — conforme justificado no TP1 Ex 2B — e *Reliable* para comandos críticos de estado e missões), isolando o domínio de percepção/planejamento em alto nível do domínio determinístico de controle e segurança (*Safety Island*).

```mermaid
flowchart TD
    subgraph SENS["1. Camada de Sensores e Sincronizacao (PTP / GMSL2 / Ethernet / CAN FD)"]
        CAM["6x Cameras HDR 30Hz"]
        LID["LiDAR 360 + 2x Solid-State 15Hz"]
        RAD["5x Radares 77GHz 20Hz"]
        IMU["2x IMU 200Hz + GNSS RTK + Encoders"]
    end

    subgraph PERC["2. Modulo de Percepcao (GPU Jetson AGX Orin - 30 Hz)"]
        CALIB["Retificacao Optica (K, dist) + BEV"]
        YOLO["YOLOv8n TensorRT FP16 (Veiculos/Pedestres)"]
        LANE["Detector Faixas BEV + HLS/Sobel + Hough"]
        FLOW["Fluxo Optico Shi-Tomasi + LK + IoUTracker"]
        FUS["Fusao Multi-Sensor (Camera + LiDAR + Radar Doppler)"]
    end

    subgraph LOC["3. Modulo de Localizacao e Mapeamento (20-50 Hz)"]
        ICP["Odometria ICP + Deskewing IMU"]
        GSLAM["Graph-SLAM / NDT sobre HD Map do Campus"]
        EKF_LOC["Filtro de Fusao Pose (IMU + Encoders + RTK + SLAM)"]
    end

    subgraph GPLAN["4. Planejamento Global (1 Hz)"]
        HDMAP["HD Map Topologico do Campus + Paradas"]
        ASTAR["Roteador Global A* / Dijkstra"]
    end

    subgraph LPLAN["5. Planejamento Local e Decisao (20 Hz)"]
        FSM["FSM Tatica (SEGUIR, ULTRAPASSAR, CEDER, FREAR, PARADO)"]
        RLP["Politica BC->RL (Negociacao de Intersecoes/Trafego)"]
        SPL["Gerador de Trajetoria Spline Cubica C1 / Frenet"]
    end

    subgraph CTRL["6. Controle e Seguranca Funcional (MCU ASIL-D - 100 Hz)"]
        PID["Controlador PID / MPC Lateral e Longitudinal"]
        SAFE["Supervisor ODD + Watchdog Heartbeat + MRM Independente"]
        DBW["Drive-by-Wire CAN FD + SecOC (Direcao, Tracao, Freio)"]
    end

    CAM --> CALIB --> YOLO --> FUS
    CALIB --> LANE --> FUS
    CALIB --> FLOW --> FUS
    LID --> FUS
    RAD --> FUS
    LID --> ICP --> GSLAM --> EKF_LOC
    IMU --> EKF_LOC
    HDMAP --> ASTAR --> FSM
    FUS --> FSM
    FUS --> RLP
    EKF_LOC --> FSM
    EKF_LOC --> SPL
    FSM --> SPL
    RLP --> SPL
    SPL --> PID --> DBW
    RAD --> SAFE
    EKF_LOC --> SAFE
    FUS --> SAFE
    SAFE --> DBW
```

### Fluxo de Dados e Desacoplamento Temporal
- **Percepção (`20–30 Hz`):** executada de forma assíncrona em GPU dedicada, combinando detecção visual (`YOLOv8n`), faixas BEV e rastreamento temporal (**Filtro de Kalman + `IoUTracker`**) com **LiDAR e Radar** para fornecer distância métrica e velocidade vetorial reais — observando-se que **caixas 2D monoculares atuam apenas como proxy visual de risco, nunca como medição métrica direta de profundidade**, e que técnicas de subtração de fundo (**MOG2 / KNN**) são restritas a câmeras fixas de infraestrutura do campus (pois o movimento da câmera embarcada quebra a hipótese de fundo estático).
- **Localização (`50–200 Hz`):** filtro de predição inercial a `200 Hz` corrigido a `10–20 Hz` por casamento de scans LiDAR contra o HD Map (Graph-SLAM / Factor Graph) e RTK com monitoramento contínuo de integridade (inovação, covariância e *fix type*), garantindo erro lateral inferior a `0,10 m`.
- **Planejamento Global (`1 Hz` ou sob evento):** algoritmo **`A*`** sobre o grafo topológico de vias do campus sujeito à **geofence do ODD**, removendo dinamicamente segmentos interditados por obras ou eventos e garantindo que nenhuma rota saia do domínio validado.
- **Planejamento Local (`20 Hz`):** combina a Máquina de Estados Finitos auditável (prioridade absoluta a pedestres e perda persistente de faixa) com política aprendida `BC → RL` para interações complexas, gerando curvas suaves `C¹` via `CubicSpline` validadas contra colisão antes de ir ao atuador.
- **Controle e Segurança (`100 Hz`):** executados em microcontrolador determinístico separado da GPU, fechando a malha lateral/longitudinal via PID/MPC com anti-windup e monitorando o *heartbeat* da pilha de IA.

---

## 3. Seleção de Técnicas por Módulo Referenciando Implementações Reais de DR2 e DR4

A tabela abaixo fundamenta cada módulo da arquitetura proposta em **10 implementações experimentais reais realizadas ao longo de DR2 (Visão Computacional) e DR4 (Veículos Autônomos)**, comparando os valores medidos em nossos laboratórios frente às alternativas técnicas descartadas.

| Módulo da Arquitetura | Técnica Escolhida | Origem (DR2 / DR4) | Evidência Empírica Real Medida nos Experimentos | Justificativa de Escolha vs. Alternativas |
| :--- | :--- | :---: | :--- | :--- |
| **Pré-processamento Óptico** | Calibração Pinhole + `cv2.undistort` | **DR2 AT Ex 1A** | Erro de reprojeção **`0,0539 px`**, latência **`4,79 ms`** (`208,8 FPS`), `18,2 MB` RAM | Indispensável para eliminar distorção radial antes da homografia BEV e fusão câmera-LiDAR; superior a operar sobre imagens não retificadas que degradam métricas de distância. |
| **Classificação Auxiliar** | `MobileNetV2` via runtime otimizado (`OpenCV DNN` / TensorRT) | **DR2 AT Ex 2A** | **`9,93 ms`** (`100,7 FPS`, `14,2 MB` RAM) vs `48,50 ms` (`385,0 MB`) em Keras/TF (`4,9×` mais rápido, `27,1×` menos RAM, Top-1 `71,8%`) | Comprova empiricamente a necessidade de motores de inferência compilados (OpenCV DNN / TensorRT) no veículo em vez de frameworks Python interpretados. |
| **Detecção de Obstáculos** | `YOLOv8n` (evolução do `YOLOv4-tiny`) em FP16/INT8 + `IoUTracker` | **DR2 AT Ex 3A/3B** + **DR4 TP2 Ex 4B** + **AT Ex 1B/4A** | DR2: `YOLOv4-tiny` (`24,37 ms`, `mAP@0.5=40,2%`, `88,5%` TP pedestres) + `IoUTracker` (`0,45 ms`, `0` ID switches). DR4 AT Ex 1B: `YOLOv8n` **`10,00 ms`** (`45,3%` do agente, `0%` colisões); AT Ex 4A: `1.753` detecções em 5×500 steps a **`58,69 FPS` de pipeline** (`35,75 FPS` loop fechado, `292,70 m` médios); TP2: `skip=2` recuperou `+29,9%` FPS | Melhor equilíbrio precisão-latência que `SSD MobileNet v2` (`35,0%` mAP, `19%` FN em pedestres distantes) e muito mais viável que `FCN-ResNet50` (`176,20 ms` / `5,7 FPS` no DR2 AT Ex 4A). Caixas 2D monoculares são usadas estritamente como *proxy* visual de risco (jamais como distância métrica sem LiDAR/radar). |
| **Detecção de Faixas** | Homografia BEV + Segmentação `HLS + Sobel X` + `Canny/Hough` + Polinômio 2º grau | **DR4 TP1 Ex 3A/3B** + **TP2 Ex 2A** + **AT Ex 1B** | TP2 Ex 2A: `Canny 100/200` em `0,215–1,220 ms` (bordas de 1 px). AT Ex 1B: detector BEV completo em **`7,97 ms/step`** com desvio lateral médio de **`0,285 m`** (`90,3%` detecção válida) em rotas procedurais | Interpretável, auditável e independente de GPU; supera `DoG` (`5,48 ms`, menor precisão) e complementa o HD Map quando há obras ou desvios temporários no campus. |
| **Fluxo Óptico e Velocidade Relativa** | Keypoints `Shi-Tomasi` + Fluxo Óptico Piramidal `Lucas-Kanade` | **DR4 TP2 Ex 3B** + **AT Ex 1B** | TP2 Ex 3B: `Shi-Tomasi` **`6,68×`** mais rápido que `Harris` (`6,335 ms` vs `42,321 ms`, `100%` rastreamento). AT Ex 1B: **`3,75 ms/step`** desenhando vetores e calibrando velocidade (`MAE 1,20–1,46 m/s`) | Fornece redundância visual de movimento e estimativa de *Time-to-Collision* (TTC) por divergência radial, a uma fração do custo de fluxo óptico denso (Farneback/RAFT). |
| **Comunicação Embarcada** | `CAN FD` (atuadores) + `UDP/DDS Best-Effort` (sensores) | **DR4 TP1 Ex 2A/2B** | TP1 Ex 2A: `150` quadros CAN a `10 Hz` sem perda. TP1 Ex 2B: UDP com latência **`0,078 ms`** (`p95=0,107 ms`, jitter `0,024 ms`) | `CAN FD` suporta payloads de 64 bytes e autenticação `SecOC` (inviável no CAN 2.0A de 8 bytes); `UDP` evita *Head-of-Line Blocking* do TCP em streaming de câmera/LiDAR. |
| **Localização e SLAM** | `Odometria ICP` + `Graph-SLAM` (evolução do `EKF-SLAM`) + `IMU/RTK` | **DR4 AT Ex 2A/2B** | Ex 2A: ICP 360° (`σ=0,05 m`, 50 scans) com drift final **`0,2163 m`** (`3,04%`). Ex 2B: EKF-SLAM mapeou `8/8` landmarks e reduziu erro médio em **`79,74%`** (`0,1795 m → 0,0364 m`) e erro final em **`64,03%`** | ICP puro acumula drift; EKF-SLAM prova correção eficaz em pequeno porte, mas escala em $O(N^2)$ na covariância; logo, adota-se **Graph-SLAM esparso** ($O(N)$ com fechamento de loop global) para o campus inteiro. |
| **Decisão Tática e Aprendizado** | `FSM Auditável` (regras de segurança) + Política `BC → RL (PPO)` + `DAgger` offline | **DR4 TP3 Ex 3A/3B** + **AT Ex 1A/3A/3B** | AT Ex 1A: FSM L2/L3 com **`0` colisões** em 500 steps. TP3 Ex 3B: DAgger mitigou *distribution shift* em curvas (`+20,9%` distância, `1 → 0` colisões). AT Ex 3A/3B: `PPO 100k` (`20,572`, `20%` col) superou `DQN 100k` (`14,115`, `65%` col); `BC → RL (+50k)` melhorou sobre `BC` (`18,990 → 19,573`, colisões `30% → 25%`) em `39%` menos tempo que PPO puro | FSM garante determinismo legal e prioridade absoluta a pedestres; `BC → RL` evita exploração aleatória insegura do RL do zero e supera o *distribution shift* puro de BC em tráfego estocástico. |
| **Planejamento de Trajetória** | Interpolação `Spline Cúbica C¹` (`scipy.interpolate.CubicSpline`) | **DR4 TP3 Ex 4B** + **AT Ex 1B** | TP3 Ex 4B: mudança de faixa concluída em `3,40 s`, desvio máximo **`0,3080 m`**, erro de heading `0,716°`, **`0` infrações**; AT Ex 1B: planejamento em **`0,38 ms/step`** | Garante continuidade de posição e orientação (`C¹`) com custo sub-milissegundo, evitando saltos bruscos de esterçamento comuns em planejadores puramente geométricos por segmentos retos. |
| **Controle de Baixo Nível** | Controlador `PID` sintonizado com anti-windup (evoluível para `Stanley` / `MPC`) | **DR4 TP3 Ex 4A** + **AT Ex 3B** | TP3 Ex 4A: sintonia equilibrada (`0,14 / 0,002 / 0,06`) atingiu `MAE = 0,0112 m`, **`0` colisões** em 3×200 steps. AT Ex 3B: `PID` atingiu **`23,594`** de recompensa, **`0,0%` colisões** e **`100,0%`** conclusão de rota (`0,00 s` de treino); AT Ex 1B: **`0,02 ms/step`** | Frente às alternativas clássicas: **Pure Pursuit** é simples em baixa velocidade mas pode cortar curvas se o *lookahead* for fixo; **Stanley** acopla *cross-track* e *heading* exigindo pose de alta precisão (pode oscilar em velocidade muito baixa); **MPC** otimiza restrições físicas em horizonte futuro ao custo de solver e latência maiores. O **PID com anti-windup** entrega baseline determinístico, baixo custo computacional e certificabilidade ISO 26262, podendo evoluir para MPC no veículo de produção. |

---

## 4. Análise de Requisitos de Hardware Embarcado

A experiência de DR2 AT (restrição de `5 W` em Raspberry Pi 4 / Jetson Nano, onde `FCN-ResNet50` operava a apenas `5,7 FPS`) e de DR4 AT Ex 1B (onde `YOLOv8n` em CPU desktop consumiu `10,66 ms`, ou `46,2%` do processamento do agente) demonstra que um veículo SAE L4 com **6 câmeras HDR + 3 LiDARs + 5 radares + SLAM + planejamento** não pode ser embarcado em um SBC de 5 W, exigindo uma **arquitetura computacional heterogênea dual-domain**:

### 4.1 Plataforma Computacional Especificada

| Subsistema | Hardware Selecionado | Capacidade Computacional | Memória / E/S | Consumo Elétrico | Função na Arquitetura |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Computador Principal (IA + SLAM)** | **NVIDIA Jetson AGX Orin 64GB Industrial** (perfil 40 W) | 275 TOPS (INT8) / GPU Ampere 2048 núcleos / CPU 12-core ARM Cortex-A78AE | 64 GB LPDDR5 (204 GB/s), 10 GbE, 8× GMSL2, 2× CAN FD | **40 W** (pico 60 W) | Inferência paralela YOLOv8n/TensorRT nas 6 câmeras, BEV, Fluxo LK, Graph-SLAM 3D, FSM e BC→RL |
| **Ilha de Segurança (Safety MCU)** | **Infineon AURIX TC397 (TriCore ASIL-D)** | 6 núcleos lockstep 300 MHz | 16 MB Flash ECC, CAN FD + Ethernet determinística | **5 W** | Controle PID 100 Hz, monitoramento de *watchdog*, fusão direta com Radar frontal e execução autônoma de MRM |
| **Switch e Energia** | Switch Automotive Ethernet 1000BASE-T1 + Conversor DC-DC isolado | Comutação L2 com hardware PTP (IEEE 1588) | 8 portas GbE + PoE/12V sensores | **15 W** | Sincronização temporal `< 1 ms` e alimentação redundante (bateria principal + bateria auxiliar 12 V de backup) |
| **Conjunto Sensorial** | 6 Câmeras + 3 LiDARs + 5 Radares + 2 IMUs + GNSS RTK | — | — | **~58 W** | Aquisição contínua 360° |
| **TOTAL EMBARCADO** | **Sistema Computacional + Sensores** | — | — | **~118 W** | Representa **< 1,5%** da potência média de tração do *shuttle* (bateria `20 kWh` -> impacto `< 2%` na autonomia) |

*Notas de engenharia embarcada e privacidade:* (1) A **NVIDIA Jetson AGX Orin 64GB** é adotada como referência de prototipagem embarcada — **não constitui por si só uma ECU automotiva L4 certificada**, razão pela qual o caminho de segurança é isolado no **AURIX TC397 (ASIL-D)**; (2) O armazenamento local utiliza **SSD NVMe industrial em buffer circular** para telemetria (*black-box*), com **anonimização/retenção limitada de vídeo** em conformidade com privacidade institucional (LGPD) e **atualizações OTA assinadas com rollback controlado** e segmentação de rede conforme **ISO/SAE 21434**; (3) O projeto térmico prevê dissipação ativa/passiva dimensionada para evitar *thermal throttling* sob carga simultânea de todas as redes e sensores.

### 4.2 Orçamento de Latência Máxima Tolerada (*End-to-End Latency Budget*)

Na velocidade máxima do ODD do campus (`30 km/h` = `8,33 m/s`), a distância de frenagem de emergência com desaceleração confortável/segura de `5,0 m/s²` é `6,94 m`. Fixando o orçamento máximo tolerado do ciclo completo **sensor → atuação** em **`≤ 80 ms`** (garantindo deslocamento de reação `< 0,67 m` antes do início da frenagem):

| Estágio do Pipeline | Orçamento Máximo Alocado | Referência Esperada em Jetson AGX Orin (FP16/INT8) | Margem de Segurança |
| :--- | :---: | :---: | :---: |
| Captura de câmera/LiDAR + transferência DMA/Ethernet | `15 ms` | `~8 ms` | `7 ms` |
| Percepção Profunda (YOLOv8n TensorRT INT8 em 6 câmeras em lote) | `20 ms` | `~6–9 ms` (vs `10,66 ms` CPU single-cam no AT Ex 1B) | `11 ms` |
| Detecção de faixas BEV + Fluxo LK + Fusão Multi-Sensor 3D | `15 ms` | `~7 ms` | `8 ms` |
| Localização (EKF/Graph-SLAM atualização) + Planejamento Local (FSM/Spline) | `15 ms` | `~6 ms` | `9 ms` |
| Controle PID/MPC (MCU 100 Hz) + Barramento CAN FD + Atuação Freio | `15 ms` | `~8 ms` (PID `< 0,1 ms` no AURIX) | `7 ms` |
| **TOTAL PONTA-A-PONTA (p99)** | **`≤ 80 ms`** | **`~35–38 ms` (equivalente a > 26 Hz contínuos)** | **`> 40 ms` de folga** |

---

## 5. Cenários Críticos de Falha, Normas de Segurança e Degradação Graciosa (MRM)

A estratégia de segurança funcional e cibernética referencia quatro pilares normativos — **ISO 26262** (segurança funcional de sistemas E/E veiculares), **ISO 21448 — SOTIF** (insuficiências da funcionalidade pretendida sem falha de hardware), **ISO/SAE 21434** (cibersegurança automotiva, autenticação CAN SecOC e atualizações assinadas) e **UL 4600** (estruturação formal do *Safety Case* em *claims*, argumentos e evidências) —, com modos de falha analisados por **FMEA/FTA** e validados via injeção de falhas em **HIL**. Em todos os casos, o fallback para **Condição de Risco Mínimo (MRM)** é executado localmente pelo ADS sem depender de conectividade com a central de teleoperação:

### Cenário 1: Perda Súbita do LiDAR 360° ou Cegueira das Câmeras Frontais (Ofuscamento / Chuva Forte / Falha de Hardware)
- **Mecanismo de Detecção:** o nó supervisor monitora a taxa de chegada de pacotes (`timeout > 150 ms`), o número mínimo de pontos válidos do LiDAR (`< 30%` do nominal) e métricas fotométricas das câmeras (saturação `> 85%` dos pixels por ofuscamento ou queda abrupta de variância do Laplaciano indicando lente obstruída/embaçada).
- **Degradação Graciosa e MRM:**
  1. **Modo Degradado Imediato (`t < 100 ms`):** isola o sensor comprometido da fusão para impedir injeção de falsos negativos; mantém percepção ativa pela modalidade remanescente (Câmeras + Radares caso o LiDAR falhe; LiDAR + Radares caso as câmeras ceguem).
  2. **Redução de Envelope:** limita imediatamente a velocidade máxima para **`10 km/h` (`2,78 m/s`)** e amplia a distância longitudinal de segurança em `+50%`.
  3. **Execução de MRM:** planeja uma trajetória `CubicSpline` até o próximo ponto seguro de acostamento/recuo mapeado no HD Map (em `< 30 m`), aciona o pisca-alerta, estaciona completamente (`PARADO`), aplica freio de estacionamento elétrico e transmite alerta de diagnóstico à central do campus.

### Cenário 2: Perda de GNSS/RTK Combinada com Divergência do SLAM (Trecho Coberto, Passarela ou Obra Não Mapeada)
- **Mecanismo de Detecção:** perda de fixação RTK (`HDOP > 2,5`) simultânea à elevação do resíduo de registro ICP (`RMSE > 0,35 m`) ou crescimento da incerteza posicional do filtro de localização acima do limite seguro (`√tr(P_xy) > 0,35 m`, métrica monitorada diretamente no AT Ex 2B).
- **Degradação Graciosa e MRM:**
  1. **Fallback Local-Inercial:** comuta automaticamente para localização relativa de curto horizonte via fusão **IMU 200 Hz + Encoders de Roda + Fluxo Óptico Shi-Tomasi/LK** (`3,92 ms`), ancorada lateralmente pelo detector visual de faixas BEV (`0,34 m` médio no AT Ex 1B) e pelos corredores livres dos LiDARs laterais.
  2. **Restrição Operacional:** reduz velocidade para **`8 km/h`**, proíbe manobras de ultrapassagem (`ULTRAPASSAR` desabilitado na FSM) e restringe o veículo estritamente ao seguimento da faixa atual.
  3. **Condição Limite (MRM):** se a incerteza exceder `0,50 m` ou se as faixas/bordas de meio-fio ficarem ambíguas por mais de `1,5 s`, executa parada controlada na própria faixa com aviso sonoro/visual externo aos pedestres e solicita assistência remota (*waypoint* assistido pela central).

### Cenário 3: Travamento da GPU Principal (Jetson AGX Orin) ou Violação de Deadline do Pipeline de IA
- **Mecanismo de Detecção:** o microcontrolador de segurança **AURIX TC397 (ASIL-D)** recebe um *heartbeat* cíclico a `50 Hz` com contador rolante e CRC-16 sobre CAN FD vindo do nó planejador na Jetson Orin. A ausência de `2` quadros consecutivos (`> 40 ms`) ou latência de percepção `> 120 ms` sinaliza falha crítica do computador principal.
- **Degradação Graciosa e MRM:**
  1. **Desconexão Fail-Operational (`t < 50 ms`):** o MCU ASIL-D abre o relé lógico de comandos da Jetson Orin e assume o controle direto do barramento Drive-by-Wire.
  2. **Trajetória de Contingência Pré-Carregada:** o MCU mantém em memória local a última trajetória de emergência livre de colisão (atualizada a `20 Hz` antes da falha), combinando-a com leitura direta do **Radar 77 GHz frontal** (conectado em barramento redundante diretamente ao MCU).
  3. **Parada Segura Independente:** aplica perfil de desaceleração controlada (`-3,5 m/s²`, ou `-6,0 m/s²` se o radar indicar obstáculo iminente), mantendo esterçamento suave pelo PID embarcado até velocidade zero, ativa travamento de freio, destrava portas de emergência internas e envia pacote de telemetria crítica via modem 4G/5G independente para a central do campus.

---

## 6. Roadmap de Desenvolvimento em 4 Fases com Milestones Mensuráveis

O ciclo de engenharia até a operação SAE L4 no campus universitário é estruturado em **12 meses (4 fases trimestrais)** com critérios objetivos de passagem (*stage-gates*) entre fases. *Nota metodológica:* os milestones abaixo representam **metas propostas de validação e critérios de aprovação planejados** — e não resultados operacionais já alcançados pelo protótipo acadêmico.

| Fase e Período | Escopo Técnico Principal | Milestones Mensuráveis (Metas Propostas / Stage-Gates) |
| :--- | :--- | :--- |
| **Fase 1 (Meses 1–3)**<br>*Gêmeo Digital, SIL e Mapeamento HD* | Construção do gêmeo digital do campus (MetaDrive/CARLA + ROS 2), levantamento inicial do HD Map via LiDAR 360° + Graph-SLAM, testes unitários de FSM/PID, 100 cenários simulados (incluindo pedestres, ciclistas e falhas) e treinamento `BC → RL`. | • **100 cenários versionados** + **10.000 km** simulados com **0 colisões evitáveis** e `≥ 99,5%` de permanência na faixa.<br>• Erro global do HD Map (Graph-SLAM com fechamento de loop) **`≤ 0,08 m`** RMSE.<br>• Latência simulada ponta-a-ponta `p95 ≤ 50 ms` em benchmark HIL na Jetson AGX Orin. |
| **Fase 2 (Meses 4–6)**<br>*Integração Veicular e Pista Fechada* | Instrumentação completa do *shuttle* elétrico (câmeras, LiDAR, radar, GNSS/INS), calibração intrínseca/extrínseca documentada, integração Drive-by-Wire via CAN FD + SecOC e validação dos controladores PID/Spline e dos 3 cenários de falha/MRM (FMEA/FTA) no AURIX TC397 em pista fechada. | • Erro de reprojeção óptica **`< 0,10 px`** e alinhamento câmera-LiDAR **`< 2,0 cm`**.<br>• **100%** de sucesso em 50 ensaios consecutivos de AEB diante de pedestre/veículo parado a `15–25 km/h` e **30 minutos contínuos** em pista fechada com integridade monitorada.<br>• **100%** de ativação correta do MRM nos 3 modos de falha injetados (detecção `< 100 ms`). |
| **Fase 3 (Meses 7–9)**<br>*Piloto Supervisionado no Campus (Safety Driver)* | Circulação controlada no trajeto real do campus em horários de menor e depois médio fluxo, com motorista de segurança a bordo e registro integral de telemetria; ciclos iterativos de **DAgger / BC→RL** sobre casos de borda reais (chuva leve, aglomerações em saídas de aula). | • **`1.000 km`** acumulados em operação real controlada no campus com testes de MRM validados.<br>• Taxa de intervenções de segurança (*disengagements*) **`< 1 a cada 100 km`** nos últimos 30 dias.<br>• Desvio lateral médio real **`≤ 0,15 m`** e precisão de parada nos pontos de embarque **`≤ 0,30 m`**. |
| **Fase 4 (Meses 10–12)**<br>*Certificação ODD e Operação SAE L4* | Retirada gradual do motorista de segurança mediante telemonitoramento (sem substituir fallback local), auditoria formal do *Safety Case* (**UL 4600 / ISO 26262 / ISO 21448 / ISO/SAE 21434**), validação estendida e aprovação institucional/regulatória. | • **`10.000 km`** de validação operacional L4 limitada no ODD do campus.<br>• Disponibilidade de localização **`≥ 99,9%`** dentro do ODD e disponibilidade de frota **`≥ 99,5%`**.<br>• Latência ponta-a-ponta em produção **`p99 ≤ 80–100 ms`** e `0` violações de ODD sem MRM. |
