# QDQN Fraud Detection — Versão Corrigida + Benchmark

Versão corrigida do QDQN (Quantum Deep Q-Network) para detecção de fraude,
pronta para rodar localmente e com um **benchmark em JSON** para você
acompanhar progresso e comparar o modelo quântico com um baseline clássico.

## Arquivos

| Arquivo | O que é |
|---------|---------|
| `qdqn_fraud.py` | Script principal: modelos, treino, avaliação e exportação do benchmark |
| `fraud_env.py` | Ambiente de fraude (estilo Gymnasium) + gerador de dados sintéticos |
| `prepare_real_data.py` | Baixa/processa o dataset REAL (ULB) nos CSVs esperados |
| `stats_toolkit.py` | Funções estatísticas (bayesianas, Jeffreys, McNemar, DeLong, Bayes factor) |
| `statistical_analysis.py` | Análise estatística completa + plots + relatório |
| `benchmark.json` | Resultado de uma execução de referência (baseline) |
| `stats_report.md`, `stats_results.json` | Saída da análise estatística (1 execução) |
| `stats_multiseed.json` | Comparação multi-seed (teste t bayesiano correlacionado) |
| `fig_dashboard.png`, `fig_diagnostics.png` | Figuras da análise |
| `requirements.txt` | Dependências |

## Dados reais (dataset ULB Credit Card Fraud)

Os CSVs `creditcard_quantum_*.csv` são subconjuntos under-sampled do dataset
**ULB Credit Card Fraud** (284.807 transações, 492 fraudes, 30 features:
Time + V1..V28 + Amount + Class). Para obtê-los:

```bash
# Opção A — OpenML, SEM login no Kaggle (id 1597):
python prepare_real_data.py --source openml

# Opção B — a partir de um creditcard.csv baixado do Kaggle:
python prepare_real_data.py --source csv --csv-path /caminho/creditcard.csv
```

Isso cria `samples_under_RL_2k/creditcard_quantum_{train,val,test}.csv`. Depois,
no `qdqn_fraud.py` (e no `statistical_analysis.py`), troque o gerador sintético por:

```python
from fraud_env import FraudEnv
env_train = FraudEnv.from_csv("samples_under_RL_2k/creditcard_quantum_train.csv")
env_test  = FraudEnv.from_csv("samples_under_RL_2k/creditcard_quantum_test.csv",
                              shuffle_each_reset=False)
```

> Use `--fraud-ratio 0.00172` no prepare para manter o desbalanceamento realista,
> ou mantenha o default 0.15 para casar com o setup sintético.

## Quantum Kernel (QSVM) — abordagem alternativa

Além do QDQN (variacional), há a família de **quantum kernels**: o computador
quântico calcula só o kernel de fidelidade `K(x,x') = |⟨φ(x)|φ(x')⟩|²` e um SVM
clássico faz o resto.

```bash
python quantum_kernel_fraud.py                  # IQP feature map, bandwidth 1.0
python quantum_kernel_fraud.py --bandwidth 0.2  # ajustado (recomendado)
python quantum_kernel_fraud.py --feature-map angle --reps 1   # baseline produto
python quantum_kernel_fraud.py --verify-hardware-kernel        # confere fidelidade
```

Pipeline: `30 features → PCA(6) → escala [0, π·bandwidth] → feature map IQP/ZZ →
kernel de fidelidade → SVC(precomputed)`. Compara com SVM RBF clássico no MESMO
teste e roda McNemar + fator de Bayes + DeLong (via `stats_toolkit`). Gera
`benchmark_kernels.json`, `bandwidth_sweep.json` e `fig_quantum_kernel.png`.

**Atenção — `bandwidth` é o hiperparâmetro crítico.** Com `bandwidth=1.0` o kernel
sofre **concentração exponencial** (vira ~identidade, inútil); encolher os ângulos
(ex.: 0.2) resolve. Na varredura sintética: F1 vai de 0.66 (bw=1.0) para 0.92
(bw=0.2), empatando com o RBF clássico (McNemar p=1.0). O atalho por statevector
torna o cálculo do kernel instantâneo na simulação; a versão fiel a hardware
(circuito φ(x)·φ(x')†) está implementada e validada (`--verify-hardware-kernel`).

```bash
# Treina os dois modelos, captura predições/scores e roda toda a bateria:
python statistical_analysis.py

# Comparação robusta entre execuções (variabilidade de treino):
python statistical_analysis.py --multi-seed 5
```

Gera: posteriores Beta por métrica (priors de Jeffreys/Uniforme/Haldane) com HDI,
intervalos de confiança (Wald, Wilson, Agresti-Coull, Clopper-Pearson, **Jeffreys**),
comparação bayesiana de proporções com ROPE, **McNemar** (exato + χ² + bayesiano),
**fator de Bayes na escala de Jeffreys**, **AUC com teste de DeLong** + bootstrap
pareado, Average Precision, Cohen's κ e MCC, mais o teste **t bayesiano correlacionado**
no modo multi-seed. Tudo em `stats_report.md` / `stats_results.json` e nas duas figuras.

> A primeira execução treina os modelos e salva `test_predictions.npz`; execuções
> seguintes da análise reutilizam o cache (instantâneo). Use `--no-cache` para refazer.

## Como rodar

```bash
pip install -r requirements.txt
python qdqn_fraud.py
```

Isso treina o **baseline clássico** e o **QDQN quântico**, avalia em
validação/teste e salva tudo em `benchmark.json`.

### Opções úteis

```bash
# Mais episódios (treino mais longo)
python qdqn_fraud.py --episodes 10

# Rodar só o baseline clássico (rápido, sem simulação quântica)
python qdqn_fraud.py --skip-quantum

# Acelerar otimizando a cada N passos (trade-off velocidade x qualidade)
python qdqn_fraud.py --optimize-every 4

# Ajustar tamanho dos dados
python qdqn_fraud.py --train-samples 1200 --val-samples 400 --test-samples 400

# Salvar em outro arquivo (não sobrescrever o baseline)
python qdqn_fraud.py --output benchmark_v2.json
```

> A simulação quântica é o gargalo (~6 qubits por amostra). O baseline clássico
> roda em segundos; o quântico leva alguns minutos dependendo do tamanho.

## Correções aplicadas (vs. notebook original)

1. **Encoder termina em `Tanh` + escala `× π`** — o original usava `ReLU`, que
   produz só valores positivos `[0, +∞)` e desperdiçava metade da esfera de Bloch.
2. **Decoder NÃO começa com `ReLU`** — o original zerava os valores negativos das
   expectativas Pauli-Z (que ficam em `[-1, 1]`), perdendo ~50% da informação.
3. **Inicialização de pesos uniforme em `[-π, π]`** — substitui a normalização
   min-max que distorcia a distribuição.
4. **Recompensa assimétrica** (FN custa caro) — desincentiva o colapso para
   "tudo legítimo" que aparecia nos logs originais (recall caindo 0.42 → 0.01).
5. **Learning rate menor (1e-4) + gradient clipping** — estabilidade no treino.
6. **Baseline clássico equivalente** — mesma arquitetura, com a VQC trocada por uma
   camada linear de mesma largura. Permite comparação justa "quântico vs clássico".

## Usar SEUS dados reais

O ambiente já suporta CSV (ex.: o dataset de fraude de cartão). Em `qdqn_fraud.py`,
troque a criação dos ambientes por:

```python
from fraud_env import FraudEnv

env_train = FraudEnv.from_csv("samples_under_RL_2k/creditcard_quantum_train.csv")
env_val   = FraudEnv.from_csv("samples_under_RL_2k/creditcard_quantum_val.csv",
                              shuffle_each_reset=False)
env_test  = FraudEnv.from_csv("samples_under_RL_2k/creditcard_quantum_test.csv",
                              shuffle_each_reset=False)
```

`from_csv` espera uma coluna de label chamada `Class` (mude com `label_col=...`).

## Como ler o `benchmark.json`

```
metadata        -> data/hora, descrição
config          -> todos os hiperparâmetros usados
data_stats      -> tamanho dos splits, proporção de fraude
results
  classical_dqn -> params, tempo, history (por episódio), val, test
  quantum_qdqn  -> idem
comparison      -> F1/recall de teste lado a lado + delta quântico-clássico
```

### Acompanhando progresso

Cada execução gera um JSON com a mesma estrutura. Para comparar versões:
salve com `--output benchmark_vX.json` e compare o bloco `comparison` e os
`test` de cada modelo. As métricas-chave para fraude são **recall** (não deixar
fraude passar) e **F1** (equilíbrio com precisão); `frr` é a taxa de fraudes
não detectadas entre os negativos.

## Resultado da execução de referência (incluída)

Dados sintéticos, 6 episódios, 600 amostras de treino. Conjunto de teste:

| Modelo | F1 | Recall | Precision | Acc |
|--------|----|--------|-----------|-----|
| Clássico | 0.81 | 0.81 | 0.81 | 0.94 |
| Quântico (QDQN) | 0.69 | 0.68 | 0.71 | 0.91 |

> Nota honesta: aqui o clássico supera o quântico — coerente com o estado atual
> da área, onde QML ainda não mostra vantagem clara para fraude em dados tabulares.
> O valor deste setup é servir de base controlada para seus experimentos.
