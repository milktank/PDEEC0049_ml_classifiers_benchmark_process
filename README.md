# Benchmark de classificadores para deteção de falhas fotovoltaicas

Projeto da disciplina de Machine Learning (PDEEC) para comparar classificadores
na identificação de falhas em módulos fotovoltaicos. O objetivo é estabelecer
um protocolo de avaliação comum e analisar o desempenho de diferentes modelos
supervisionados no mesmo conjunto de dados.

## Contexto e âmbito

A proposta da disciplina considera um conjunto de medições elétricas e
ambientais de módulos fotovoltaicos e cinco classes de falha: circuito aberto,
sobreaquecimento, curto-circuito, envelhecimento e sombreamento/sujidade. O
fluxo de dados higienizados usado nesta implementação contém 656 observações e
10 features, além da classe-alvo.

Esta versão implementa a comparação de classificadores por validação cruzada
K-Fold. A proposta também menciona a previsão de falhas iminentes por regressão
linear como objetivo secundário; essa funcionalidade ainda não está
implementada. Os classificadores atuais são os estimadores do scikit-learn;
não há implementações manuais de algoritmos.

## Arquitetura e fluxo

Todo o benchmark está em [`kfold_classifiers_benchmark.py`](./kfold_classifiers_benchmark.py).
As experiências correm pela ordem do artigo e seguem sempre a mesma linha:

1. `load_dataset()` lê as 656 observações higienizadas. `clean_dataset()` mostra
   como se obtêm a partir das 700 originais (28 duplicados e 16 linhas com Voc
   implausível).
2. `prepare_dataset()` dá um `source_id` a cada observação e `repeated_kfold()`
   cria os 50 splits (5 folds × 10 repetições, `random_state=42`), iguais para
   todas as experiências.
3. `run_experiment()` percorre os cenários da experiência. Cada cenário é um
   conjunto de argumentos de `compare_classifiers()`.
4. `compare_classifiers()` percorre os splits: aplica a técnica
   ao treino, treina cada classificador e avalia-o no teste.
5. `compare_scenarios()` compara cada cenário com a referência, split a split,
   com o teste t corrigido (Nadeau & Bengio) e o ajuste de Holm.

### Experiências

| Nome | Artigo | Cenários |
|---|---|---|
| `dataset` | IV-A, Tabela II | Treino com o dataset higienizado ou com o original |
| `tuning` | IV-B, Tabela II | Hiperparâmetros default ou otimizados por nested cross-validation |
| `augmentation_default` | IV-C1, Tabela III | Class weights, Zero-out, ruído gaussiano e SMOTE, com defaults |
| `augmentation_tuned` | IV-C1 | As mesmas técnicas e random oversampling, com modelos otimizados |
| `missing_data` | IV-C2, Fig. 3 | 5 a 30 % de células em falta, com quatro métodos de imputação |
| `sensor_failure` | IV-C2 | Cada feature perdida no teste, ou removida com novo treino |
| `data_quality` | IV-C3 | Features físicas e etiquetas de treino erradas |
| `analyses` | IV-B, IV-C3 | Importância das features, amostras quase iguais e deteção das linhas implausíveis |

### Acrescentar uma técnica

Uma técnica que altera só o treino é uma função `(X_train, y_train,
random_state)` que devolve o novo treino e entra num cenário como `expansion`.
Se também degrada o teste, recebe `(X_train, X_test, random_state)` e entra como
`perturbation`. O ciclo de avaliação não muda.

## Classificadores e avaliação

Logistic Regression, Random Forest, k-Nearest Neighbors, Gaussian Naive Bayes e
uma rede neuronal (MLP), todos do scikit-learn. Cada classe `*Model` tem três
configurações:

- `default()`: hiperparâmetros por omissão;
- `build()`: hiperparâmetros otimizados e fixos, os mais escolhidos na procura;
- `search()`: procura em grelha com validação cruzada interna em cada split.

Class weights só se aplicam a Logistic Regression e Random Forest. A
normalização, a imputação e a procura aprendem só com o treino de cada split.
Os hiperparâmetros fixos foram escolhidos com os mesmos 50 splits, por isso as
experiências que os usam podem ser ligeiramente otimistas.

A métrica principal é a balanced accuracy, acompanhada do recall de
Shading/Soiling, a classe mais rara. Os relatórios incluem ainda Accuracy, Macro
F1-score, o relatório por classe e a matriz de confusão.

## Requisitos e dados

É necessário Python 3. Recomenda-se criar um ambiente virtual para manter as
dependências do projeto isoladas das restantes instalações Python.

No macOS/Linux, a partir da raiz do repositório:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

No Windows, use:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Execute o benchmark com o ambiente virtual ativado. Para voltar a ativá-lo
numa sessão futura no macOS/Linux, use `source .venv/bin/activate`.

O script espera encontrar `fault_data_higienizado.csv` na mesma pasta que
`kfold_classifiers_benchmark.py`. A experiência `dataset` e a deteção de linhas
implausíveis usam também `fault_data.csv`. Os dois estão no repositório.

## Executar

```bash
python kfold_classifiers_benchmark.py                             # tudo
python kfold_classifiers_benchmark.py --only augmentation_default # Tabela III
python kfold_classifiers_benchmark.py --quick                     # 5 splits, para verificar
python kfold_classifiers_benchmark.py --list                      # nomes disponíveis
python -m pytest -q tests
```

A execução completa é demorada, sobretudo `tuning`. Ao lado do script ficam, com
timestamp:

- `kfold_results_<experiência>_*.txt`: resumo e relatórios completos;
- `kfold_results_<experiência>_*.csv`: uma linha por split, cenário e classificador;
- `kfold_results_whole_*.txt`: os resumos de todas as experiências;
- `kfold_splits_*.csv`: as amostras de teste de cada split.

## Versões anteriores

`RC_version/` e `smote_benchmark.py` são os programas de onde vieram várias
destas experiências. Ficam no repositório para consulta. O SMOTE e o ruído
gaussiano de `smote_benchmark.py` são versões diferentes das usadas agora na
Tabela III.

### Data Augmentation com protocolo único (`smote_benchmark.py`)

`smote_benchmark.py` avalia todas as estratégias de geração de dados com o
mesmo protocolo, para que os resultados sejam diretamente comparáveis:

| Estratégia | O que faz |
|---|---|
| `baseline` | Sem alteração dos dados. |
| `balanced` | `class_weight="balanced"` (LR, RF) ou priors uniformes (GNB). O kNN não tem equivalente. |
| `zeroout` | Zero-out Noise do benchmark original: 2 réplicas de cada amostra de treino, cada uma com uma feature distinta a zero. |
| `jitter` | 2 réplicas de cada amostra de treino com ruído gaussiano (σ = 3 % do desvio-padrão do treino) só nas features contínuas. |
| `smote` | SMOTE nas classes minoritárias 2 e 5. |
| `borderline` | Borderline-SMOTE: só gera amostras perto da fronteira entre classes. |
| `smotenc` | SMOTE-NC: as features de configuração (módulos, strings, paralelos) são categóricas, por isso nunca recebem valores interpolados. |

Protocolo comum:

- a geração de dados corre dentro de um `imblearn.pipeline.Pipeline`
  (geração → `StandardScaler` só em LR e kNN → classificador), por isso só é
  aplicada ao treino de cada fold; a validação usa sempre as observações reais;
- `RepeatedStratifiedKFold` (5 × 10) com os mesmos splits em todas as
  estratégias;
- diferença de Macro F1 face ao baseline com o t-test corrigido de
  Nadeau & Bengio e p-valores ajustados com Holm dentro de cada modelo.

Com o dataset completo, o `zeroout` reproduz exatamente as réplicas de
`zeroout_expansion()`; os baselines coincidem com os do benchmark original.

```bash
python smote_benchmark.py                 # todas as estratégias, 5 × 10
python smote_benchmark.py --target 0.3    # SMOTE: classes 2 e 5 a 30 % da maioritária
python -m pytest -q tests
```

## Estrutura do repositório

```text
.
├── kfold_classifiers_benchmark.py  # todas as experiências do artigo
├── fault_data.csv                  # 700 observações originais
├── fault_data_higienizado.csv      # 656 observações usadas nas experiências
├── fault_data_exclusoes.csv        # linhas removidas e o motivo
├── tests/
├── RC_version/                     # versão anterior, para consulta
└── smote_benchmark.py              # versão anterior, para consulta
```

Consulte [`CHANGELOG.md`](./CHANGELOG.md) para o histórico resumido da evolução
do código.
