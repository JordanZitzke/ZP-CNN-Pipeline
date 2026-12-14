[![Status](https://img.shields.io/badge/Status-Concluído-brightgreen)]()
[![Python](https://img.shields.io/badge/Python-3.6-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0-orange.svg)](https://www.tensorflow.org/)
[![Dataset](https://img.shields.io/badge/PDBbind-v2020-9cf.svg)](http://www.pdbbind.org.cn/)
[![Benchmark](https://img.shields.io/badge/CASF--2016-R%3D0.792-success.svg)]()

# ZP-SFCNN — Função de escore com CNN para afinidade proteína-ligante 🧠

**Pipeline completo de deep learning aplicado à descoberta de fármacos: 50 treinamentos, 12.253 complexos
proteína-ligante, avaliação estatística formal e um ganho de +0,021 em R obtido sem treinar um único modelo
a mais.**

Dissertação de Mestrado em Engenharia de Computação — FURG (2026).

---

## O que este projeto entrega

| | O que eu fiz (X) | Como medi (Y) | Como fiz (Z) |
|---|---|---|---|
| **1** | Reproduzi e atualizei uma função de escore CNN do estado da arte (OnionNet), criando uma linha de base confiável | R = **0,766 ± 0,018** no CASF-2016, com amplitude de 0,743 a 0,792 entre execuções | pipeline automatizado de ETL molecular que preparou os 12.253 complexos do PDBbind v2020 sem falhas, seguido de 10 treinamentos independentes |
| **2** | Aumentei a correlação do modelo **sem custo extra de treinamento** | R de 0,766 → **0,792** (+0,021); RMSE de 1,417 → 1,328 | ensemble por média das predições dos 10 modelos já exigidos pela análise estatística; ganho de +0,016 a +0,021 reproduzido em **todas** as 5 configurações |
| **3** | Demonstrei que os ganhos das modificações propostas são **indistinguíveis do ruído de treinamento** | 4 comparações com Welch (todos p > 0,50; \|d\| < 0,35) e 10 comparações de ensembles por bootstrap pareado | teste t de Welch, d de Cohen, IC por transformação z de Fisher, bootstrap pareado com 10.000 reamostragens e correção de Holm para comparações múltiplas |
| **4** | Diagnostiquei a **causa provável** da ausência de ganho, em vez de apenas reportá-la | esparsidade de 99,91–99,97% nos canais novos; z-scores de até ~109 para contagens unitárias | auditoria dos `StandardScaler` salvos, cálculo da desigualdade de Samuelson e prova algébrica de que canais ponderados por propriedades tabeladas colapsam em cópias do canal original após a padronização (confirmada no scaler com erro de 1e-15) |

> **Resultado honesto, não resultado conveniente.** A hipótese central do trabalho — enriquecer a entrada da
> rede com interações moleculares explícitas — **não** se confirmou. O valor de engenharia está em *como* isso
> foi estabelecido: um protocolo que separa efeito real de variabilidade de treinamento, numa área onde
> comparações com execução única ainda são comuns e os ganhos publicados são da mesma ordem do ruído.

---

## Por que o problema importa

Levar um novo medicamento ao mercado custa, em média, **US$ 1,3 bilhão**, e medir experimentalmente a afinidade
entre uma proteína-alvo e uma molécula candidata é um dos maiores gargalos desse processo. Funções de escore
são os modelos que estimam essa afinidade *in silico* e ordenam candidatos em triagens virtuais que podem
varrer bilhões de compostos — ou seja, é um problema de **regressão cujo ranking define onde o dinheiro de
laboratório será gasto**.

Referência de mercado no benchmark CASF-2016: o AutoDock Vina, uma das ferramentas clássicas mais usadas da
indústria, alcança R = 0,604. Os modelos deste trabalho ficam em **R = 0,782–0,792**.

---

## Resultados

### Posicionamento no benchmark CASF-2016 (*scoring power*, 285 complexos)

| Método | N | R | SD |
|---|---|---|---|
| AGL-Score | 285 | 0,833 | — |
| ΔVinaRF20 | 285 | 0,816 | 1,26 |
| **MergeDense (este trabalho)** | 285 | **0,792** | **1,33** |
| **Hbond (este trabalho)** | 284 | **0,788** | **1,33** |
| **Baseline (este trabalho)** | 285 | **0,785** | **1,35** |
| **Merge (este trabalho)** | 285 | **0,782** | **1,35** |
| **Hidrofóbico (este trabalho)** | 285 | **0,782** | **1,35** |
| X-Score<sup>HM</sup> | 285 | 0,609 | 1,73 |
| AutoDock Vina | 285 | 0,604 | 1,73 |
| GlideScore-SP | 258 | 0,513 | 1,89 |

Todos os métodos da tabela foram avaliados sobre o **mesmo conjunto de teste e pelo mesmo protocolo oficial**,
condição necessária para que o ordenamento seja válido.

### Efeito do ensemble (replicado em 5 configurações)

| Configuração | R individual (média de 10) | R ensemble | ΔR | RMSE ensemble |
|---|---|---|---|---|
| Baseline | 0,766 | 0,785 | **+0,020** | 1,347 |
| Hidrofóbico | 0,763 | 0,782 | **+0,020** | 1,354 |
| Hbond | 0,769 | 0,788 | **+0,019** | 1,340 |
| Merge | 0,766 | 0,782 | **+0,016** | 1,357 |
| MergeDense | 0,772 | **0,792** | **+0,021** | **1,328** |

O ensemble superou de 7 a 9 das 10 execuções individuais de cada configuração. A correlação média entre as
predições de pares de execuções ficou em 0,94–0,95: os modelos concordam em grande parte, mas erram de
formas parcialmente independentes — exatamente a condição que a decomposição erro/ambiguidade exige para
que a média reduza o erro.

### Análise estatística — por que nenhuma modificação "venceu"

| Configuração vs. Baseline | ΔR | t (Welch) | p | d de Cohen | Efeito |
|---|---|---|---|---|---|
| Hidrofóbico | −0,003 | −0,34 | 0,740 | −0,15 | Negligível |
| Hbond | +0,003 | +0,43 | 0,673 | +0,19 | Negligível |
| Merge | +0,001 | +0,10 | 0,920 | +0,05 | Negligível |
| MergeDense | +0,006 | +0,67 | 0,511 | +0,30 | Pequeno |

Na comparação entre ensembles por bootstrap pareado, 9 das 10 diferenças tiveram IC 95% contendo zero. A
única exceção (MergeDense vs. Hidrofóbico, ΔR = +0,010; p = 0,025) **não sobreviveu à correção de Holm**
(p ajustado = 0,246). Conclusão registrada como tal: nenhuma diferença detectável.

---

## Arquitetura e pipeline

```
PDBbind v2020 (19.443 complexos)
        │  remoção de medidas em IC50 (dependentes de condição experimental)
        ▼
    12.253 complexos  ──►  treino 10.968 │ validação 1.000 │ teste 285 (CASF-2016, disjunto)
        │
        │  [ETL molecular]  Open Babel (primário) + RDKit (fallback) → PDB unificado, resíduo "LIG"
        ▼
   ┌──────────────────────── geração de canais (64 × 60 = 3.840 features cada) ────────────────────────┐
   │ Canal 1 — geométrico : contagens de contatos por par de elementos (8×8) em 60 cascas             │
   │                        concêntricas até 31 Å, via MDTraj                                         │
   │ Canal 2 — hidrofóbico: pares C–C anotados pelo PLIP, remapeados ao PDB original por              │
   │                        correspondência de coordenadas 3D (tolerância 0,15 Å)                     │
   │ Canal 3 — H-bond     : pares doador/aceptor do PLIP, com orientação proteína→ligante resolvida   │
   │                        pelo campo `protisdon`                                                     │
   └──────────────────────────────────────────────────────────────────────────────────────────────────┘
        │  StandardScaler ajustado em treino+validação (11.968), aplicado sem reajuste
        ▼
   CNN 2D — entrada (64 × 60 × C), C ∈ {1, 2, 3}, canais tratados como profundidade (análogo a RGB)
        │  Conv2D 32 → 64 → 128 filtros, kernel 4×4, stride 1, sem padding, ReLU
        │  Flatten (359.040) → Densas 400-200-100 (ou 400-300-200-100 no MergeDense) → saída
        │  ~143,9 M parâmetros (99,8% na primeira conexão densa)
        ▼
   Loss = α·(1 − R) + (1 − α)·RMSE, α = 0,8   │  SGD + momento, early stopping (paciência 40)
        ▼
   10 execuções por configuração  ──►  ensemble (média)  ──►  protocolo CASF-2016 + testes estatísticos
```

**Cinco configurações analisadas** (arquitetura convolucional e hiperparâmetros idênticos — só a entrada ou a
fase densa muda, princípio de comparação controlada):

| Modelo | Canais de entrada | Densas | Parâmetros | Abordagem |
|---|---|---|---|---|
| Baseline | ch1 (geométrico) | 400-200-100 | 143.884.177 | Referência |
| Hidrofóbico | ch1 + ch2 | 400-200-100 | 143.884.689 | Data-Centric AI |
| Hbond | ch1 + ch3 | 400-200-100 | 143.884.689 | Data-Centric AI |
| Merge | ch1 + ch2 + ch3 | 400-200-100 | 143.885.201 | Data-Centric AI |
| MergeDense | ch1 + ch2 + ch3 | 400-**300**-200-100 | 143.986.701 | Arquitetural |

Cada canal extra custa apenas 512 pesos na primeira convolução e **< 1% de FLOPs** por *forward pass* — o
custo real do projeto está nas 10 execuções por configuração, não na capacidade do modelo.

---

## Decisões de engenharia que valem a leitura

**Restrição de hardware resolvida, não contornada.** A estação disponível tinha uma RTX 5090, mas a
arquitetura Blackwell exige CUDA 12.x e o TensorFlow 2.0.0 do projeto depende de CUDA 10.0 / cuDNN 7.x. Em vez
de migrar o código original (e perder a comparabilidade com o modelo de referência), os 60 treinamentos
rodaram em CPU (i9-14900K): **240 horas, ~10 dias**, com três salvaguardas acrescentadas para que execuções
longas não morressem no meio — *gradient clipping* por norma (1,0), verificação de NaN por época com
restauração dos pesos anteriores, e um termo ε no denominador da correlação de Pearson dentro da loss.

**Divergência entre artigo e código-fonte, documentada.** Os hiperparâmetros publicados pelos autores do
modelo base não coincidem com os do `train.py` que eles disponibilizaram (taxa de aprendizado, L2, α,
dropout, decaimento). Cada valor adotado tem origem registrada e critério explícito: o artigo prevalece onde
há justificativa experimental declarada; o código prevalece no resto, por ser a configuração efetivamente
executável.

**Um experimento invalidado pela própria auditoria.** Uma sexta configuração (canais ponderados por
eletronegatividade e polarizabilidade) foi treinada e **descartada da análise** após se provar que, como o
peso depende só do par de elementos e o `StandardScaler` padroniza por coluna, a padronização devolve a coluna
original: z<sub>FQ</sub> = z<sub>ch1</sub>. Cada "canal novo" era uma cópia exata do canal geométrico. A
propriedade foi confirmada numericamente no scaler salvo (diferença da ordem de 1e-15) e o mesmo teste foi
aplicado aos canais PLIP para mostrar que **estes não** se reduzem a cópias (razão desvio/média variando de
1,09 a 7,53). Treinamento perdido, conclusão preservada.

**Vazamento e viés tratados de frente.** O `StandardScaler` é ajustado só em treino+validação; o conjunto de
teste não participa de nenhuma decisão (a época salva depende exclusivamente da perda de validação, mesmo com
as métricas de teste sendo registradas no log por herança do código original); o bootstrap usa semente fixa
(42) para que ICs e p-valores sejam exatamente reprodutíveis. A ausência de filtro por similaridade de
sequência no PDBbind, limitação conhecida da área, está declarada junto com seu efeito sobre a interpretação
dos valores absolutos.

---

## Stack

**Deep learning:** TensorFlow 2.0 / Keras · NumPy · scikit-learn (`StandardScaler`)
**Estatística:** teste t de Welch · d de Cohen · Shapiro-Wilk · bootstrap pareado (10k) ·
transformação z de Fisher · correção de Holm (aplicados fora do repositório; ver Estrutura)
**Bioinformática estrutural:** MDTraj · PLIP 3.0 · Open Babel · RDKit · PyMOL (figuras)
**Dados e análise:** Pandas · PDBbind v2020 · benchmark CASF-2016 (protocolo oficial)
**Ambiente e escrita:** Conda · Linux · Git · LaTeX

---

## Estrutura do repositório

As pastas seguem a ordem do pipeline e os capítulos da dissertação (seções entre parênteses).

```
ZP-CNN-Pipeline/
├── environment/                 ambientes Conda
│   ├── prepare_complex.yaml       preparação dos complexos e features (Open Babel, RDKit, MDTraj)
│   ├── plip.yml                   PLIP 3.0
│   └── onet_env.yaml              treinamento e avaliação (Python 3.6, TensorFlow 2.0)
├── 01_preparacao/               dados, limpeza e Canal 1 (4.1, 4.2, 4.3.1)
│   ├── pipeline_onionnet.py       filtra IC50, separa treino/validação/teste e prepara os PDBs
│   ├── generate_features.py       Canal 1: contatos por par de elementos em 60 cascas
│   ├── merge_features_labels.py   junta features e pKa nos CSVs finais
│   └── run_pipeline.sh            executa as três etapas acima
├── 02_canais_plip/              Canais 2 e 3 (4.3.2)
│   ├── generate_path_for_plip.py  organiza os PDBs para o PLIP
│   ├── run_batch_plip.py          roda o PLIP em lote (um XML por complexo)
│   ├── generate_channel2_hydrophobic.py   Canal 2: contatos hidrofóbicos
│   ├── generate_channel3_hbond.py         Canal 3: ligações de hidrogênio
│   ├── merge_channels.py          ch1 + ch2 → CSVs do Modelo Hidrofóbico
│   ├── add_channel3_to_2ch.py     ch1 + ch2 + ch3 → CSVs do Modelo Merge
│   └── prepare_2ch_hbond.py       ch1 + ch3 → CSVs do Modelo Hbond
├── 03_treino/                   10 execuções por configuração (4.4, 4.5)
│   ├── train_1channel.py   + run_baseline.sh            Modelo Baseline
│   ├── train_2channel.py   + run_hidrofobico_hbond.sh   Modelos Hidrofóbico e Hbond
│   ├── train_3channel.py   + run_merge.sh               Modelo Merge
│   └── train_mergedense.py + run_mergedense.sh          Modelo MergeDense
├── 04_avaliacao/                ensemble, CASF-2016 e esparsidade (4.3.2, 4.6, 4.8)
│   ├── predict_ensemble.py        média das predições dos 10 modelos
│   ├── casf_scoring_power.py      protocolo oficial de scoring power (R e SD)
│   └── analyze_sparsity.py        esparsidade por canal, casca e par atômico
├── 05_figuras/                  figuras do Capítulo 5
│   ├── generate_unified_figures.py      distribuição de R e RMSE (10 execuções + ensemble)
│   └── generate_dispersion_figures.py   dispersão dos ensembles e individual vs. ensemble
└── experimento_fisico_quimico/  Modelo Físico-Químico: treinado e excluído da análise (4.3.3)
```

O Modelo Físico-Químico fica separado porque a padronização torna os seus canais cópias exatas do Canal 1
(Seção 4.3.3.3). O código está aqui por transparência, e não entra nos resultados.

Os testes estatísticos da Seção 4.7 (Shapiro-Wilk, Welch, d de Cohen, IC de Fisher, bootstrap pareado e
correção de Holm) são procedimentos padrão e foram aplicados fora deste repositório, sobre os arquivos
`resumo.csv` e as predições dos ensembles gerados aqui. Os parâmetros estão na dissertação, como o bootstrap
com 10.000 reamostragens e semente 42.

---

## Antes de rodar: o que alterar

Nenhum script tem caminho de máquina fixo. Os campos que dependem de onde estão os seus dados têm o comentário
`# >>> ALTERE` no código. Nos scripts `.sh`, eles também podem ser passados como variável de ambiente, sem
editar o arquivo (exemplo: `DATA_DIR=/meus/dados ./run_merge.sh`).

| Arquivo | Campo | O que colocar |
|---|---|---|
| `01_preparacao/run_pipeline.sh` | `MERGE_DATA` | pasta do PDBbind v2020 com uma subpasta por complexo |
| `01_preparacao/run_pipeline.sh` | `CASF_DIR` | pasta `coreset/` do pacote CASF-2016 |
| `01_preparacao/run_pipeline.sh` | `INDEX_GENERAL`, `INDEX_REFINED` | arquivos INDEX do PDBbind v2020 |
| `02_canais_plip/generate_path_for_plip.py` | `arquivos_lista`, `dir_base` | listas de complexos geradas na etapa 1 e pasta de saída |
| `02_canais_plip/run_batch_plip.py` | `INPUT_DIR`, `OUTPUT_DIR` | PDBs organizados para o PLIP e pasta dos relatórios XML |
| `03_treino/run_*.sh` | `DATA_DIR`, `OUT_DIR` | pasta dos CSVs de cada configuração e pasta dos resultados |
| `experimento_fisico_quimico/run_fisico_quimico.sh` | `DATA_DIR`, `OUT_DIR` | idem, para o modelo excluído |

As estruturas do PDBbind e do CASF-2016 **não** são redistribuídas aqui. Elas estão sujeitas aos termos de
uso de cada banco e precisam ser baixadas em [pdbbind.org.cn](http://www.pdbbind.org.cn/).

---

## Reprodução

### 1. Ambientes

```bash
git clone https://github.com/JordanZitzke/ZP-CNN-Pipeline.git
cd ZP-CNN-Pipeline

conda env create -f environment/prepare_complex.yaml   # etapas 1 e 2
conda env create -f environment/plip.yml               # PLIP
conda env create -f environment/onet_env.yaml          # treino, ensemble e avaliação
```

O nome de cada ambiente está na primeira linha (`name:`) do respectivo `.yaml` e pode ser alterado lá.
O TensorFlow 2.0 depende de CUDA 10.0. Em GPUs recentes, rode em CPU (`CUDA_VISIBLE_DEVICES=-1`), como
foi feito na dissertação (Seção 4.9).

### 2. Dados e Canal 1

```bash
cd 01_preparacao
bash run_pipeline.sh
```

O script filtra as medidas em IC50 (modo `relaxed`: mantém Ki e Kd, inclusive com `~`, `<` e `>`), reserva
os 285 complexos do CASF-2016 para teste, sorteia 1.000 complexos do refined set para validação (semente 42)
e prepara os PDBs unificados (Open Babel, com RDKit como reserva; resíduo do ligante renomeado para `LIG`).
Depois gera o Canal 1 e junta o pKa. Saída: `train.csv`, `val.csv` e `test.csv`, com 10.968, 1.000 e 285
complexos.

### 3. Canais PLIP

```bash
cd ../02_canais_plip
python generate_path_for_plip.py            # organiza os PDBs
python run_batch_plip.py                    # um relatório XML do PLIP por complexo

# Canal 2: uma vez por divisão, com as listas complexes_*.dat da etapa 1
python generate_channel2_hydrophobic.py -inp <complexes_train.dat> -plip_dir <RESULTS_PLIP> -out ch2_train.csv
# (repita para val e test)

# Canal 3: uma vez, com a lista de todos os complexos
python generate_channel3_hbond.py -inp <complexes_todos.dat> -plip_dir <RESULTS_PLIP> -out ch3.csv


python merge_channels.py --ch1_train train.csv --ch2_train ch2_train.csv \
                         --ch1_val val.csv     --ch2_val ch2_val.csv \
                         --ch1_test test.csv   --ch2_test ch2_test.csv   # Hidrofóbico
python add_channel3_to_2ch.py -ch3 ch3.csv -train train_2ch.csv -val val_2ch.csv -test test_2ch.csv   # Merge
python prepare_2ch_hbond.py -train train_3ch.csv -val val_3ch.csv -test test_3ch.csv                  # Hbond
```

Os índices atômicos do PLIP são mapeados ao PDB original por coordenadas 3D (tolerância de 0,15 Å), e as
distâncias são medidas no PDB original. Assim, os Canais 2 e 3 são subconjuntos do Canal 1 por construção.

### 4. Treinamento (10 execuções por configuração)

```bash
cd ../03_treino
CUDA_VISIBLE_DEVICES=-1 ./run_baseline.sh
CUDA_VISIBLE_DEVICES=-1 ./run_hidrofobico_hbond.sh hidrofobico
CUDA_VISIBLE_DEVICES=-1 ./run_hidrofobico_hbond.sh hbond
CUDA_VISIBLE_DEVICES=-1 ./run_merge.sh
CUDA_VISIBLE_DEVICES=-1 ./run_mergedense.sh
```

Cada script treina 10 vezes e tenta de novo, até 5 vezes, uma execução que termine sem modelo salvo. Ao
final, grava um `resumo.csv` com a época salva, o R e o RMSE de cada execução.

Hiperparâmetros usados nas cinco configurações (idênticos entre elas):

| Parâmetro | Valor | Origem |
|---|---|---|
| Otimizador | SGD | artigo e código |
| Taxa de aprendizado | 0,001 | código |
| Momento | 0,9 | artigo e código |
| Decaimento | 1e-6 | código |
| Regularização L2 | 0,01 | código |
| Dropout | 0,0 | artigo |
| α (loss) | 0,8 | artigo |
| Batch Normalization | densas ocultas | código |
| Batch size | 128 | artigo e código |
| Early stopping | paciência 40, Δ<sub>min</sub> 0,01 | artigo e código |
| Épocas máximas | 300 | este trabalho |
| Gradient clipping | norma 1,0 | este trabalho |
| Sementes | não fixadas (por desenho) | código |

As sementes **não** são fixadas de propósito: a variabilidade entre execuções é a grandeza que o trabalho se
propõe a medir, não a esconder. Execuções individuais não são reprodutíveis bit a bit; todas as análises a
partir das predições salvas são.

Arquivos gerados em cada execução (`<OUT_DIR>/<n>/`):

| Arquivo | Conteúdo |
|---|---|
| `model_*.h5` | arquitetura + pesos, para inferência e para compor o ensemble |
| `scaler_*.pkl` | `StandardScaler` ajustado em treino + validação, para normalizar novos dados |
| `training_log_*.csv` | perda, RMSE e R por época, para treino, validação e teste |
| `terminal_output.txt` | saída completa do treinamento |

Tempo observado: 106–330 min por execução em CPU (~2 min/época, praticamente constante entre configurações).

### 5. Ensemble e CASF-2016

```bash
cd ../04_avaliacao
python predict_ensemble.py -results_dir <OUT_DIR do Merge> -fn_test test_3ch.csv \
       -n_channels 3 -model_prefix model_3channel -scaler_prefix scaler_3channel \
       -out ensemble_merge.csv
python casf_scoring_power.py -c <caminho>/CoreSet.dat -e ensemble_merge.csv   # CoreSet.dat vem no pacote CASF-2016

python analyze_sparsity.py -fn train_3ch.csv          # esparsidade dos canais (Seção 4.3.2)
```

`-n_channels`, `-model_prefix` e `-scaler_prefix` mudam por configuração: `1`, `model_1channel` e
`scaler_1channel` no Baseline; `2`, `model_2channel` e `scaler_2channel` no Hidrofóbico e no Hbond; e `3`,
`model_3ch_dense4` e `scaler_3ch_dense4` no MergeDense.

### 6. Figuras

```bash
cd ../05_figuras
python generate_unified_figures.py \
  --resumo_1ch <...>/resumo.csv  --ensemble_1ch ensemble_baseline.csv \
  --resumo_2ch_hidro <...>       --ensemble_2ch_hidro <...> \
  --resumo_2ch_hbond <...>       --ensemble_2ch_hbond <...> \
  --resumo_3ch_plip <...>        --ensemble_3ch_plip <...> \
  --resumo_dense4 <...>          --ensemble_dense4 <...> \
  --outdir figuras/
```

`generate_dispersion_figures.py` recebe os mesmos argumentos. Os do Modelo Físico-Químico
(`--*_3ch_physchem`) são opcionais. Sem eles, as figuras saem com as cinco configurações analisadas, como na
dissertação.

---

## Limitações declaradas

- Avalia apenas o ***scoring power*** do CASF-2016; os outros três critérios do benchmark não foram testados.
- A divisão não controla similaridade de sequência ou de ligante — cenário idêntico ao do modelo original e
  dos demais métodos comparados, mas que torna otimistas os valores absolutos para alvos sem análogos no
  treinamento.
- A camada de saída herda ativação ReLU do código original, o que impede predições negativas (um complexo do
  teste recebeu predição exatamente zero no ensemble Hbond).
- As contagens raras não receberam tratamento específico (log, *clipping* de z-scores, `MaxAbsScaler`) para
  preservar a comparabilidade com o modelo de referência — é a principal frente de trabalho futuro, junto com
  canais cujos pesos variem por átomo (cargas parciais) em vez de por elemento.
- 10 execuções por configuração dimensionam a variabilidade e viabilizam os testes, mas limitam o poder para
  detectar efeitos pequenos; ausência de significância não é demonstração de equivalência (exigiria TOST com
  margem definida a priori).

---

## Autor

**Jordan Zitzke Pinho** — Mestre em Engenharia de Computação (FURG, 2026), Combi-Lab / C3.

> PINHO, J. Z. **Função de Escore com Redes Neurais para Afinidade Proteína-Ligante.** Dissertação
> (Mestrado em Computação) — Universidade Federal do Rio Grande, 2026.









