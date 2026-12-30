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
K-Fold repetida e estratificada (5 folds × 10 repetições, 50 splits). A proposta
também menciona a previsão de falhas iminentes por regressão
linear como objetivo secundário; essa funcionalidade ainda não está
implementada. Os classificadores atuais são os estimadores do scikit-learn;
não há implementações manuais de algoritmos.

## Arquitetura e fluxo

O benchmark principal está implementado em [`kfold_classifiers_benchmark.py`](./kfold_classifiers_benchmark.py)
e executa as seguintes etapas:

1. Lê o CSV higienizado.
2. `prepare_dataset()` cria um `source_id` único para cada observação e atribui
   um `fold_id` legado da primeira partição.
3. `repeated_kfold()` cria uma única tabela dos 50 splits estratificados
   (5 folds × 10 repetições, `random_state=42`), com
   `split_id`, `repeat_id`, `fold_id` e `source_id` para cada observação
   de validação. A tabela é guardada em CSV e reutilizada em todas as avaliações.
4. Executa o baseline (dados higienizados, sem augmentation nem class weights),
   com dois conjuntos de hiperparâmetros: `DEFAULT_HYPERPARAMS` e
   `OPT_HYPERPARAMS`.
5. Executa `class_weight="balanced"` para Regressão Logística e Random Forest;
   não altera o número de amostras e não se confunde com a estratificação.
6. Executa separadamente as expansões Zero-out, Gaussian Noise e SMOTE,
   sempre a partir do mesmo dataset preparado, passando a função correspondente
   no parâmetro `expansion` de `compare_classifiers()`. Cada função é
   aplicada apenas ao treino de cada split, com semente `42 + split_id`.
   Cada estratégia é avaliada com ambos os conjuntos de hiperparâmetros.
7. Guarda dez relatórios individuais (cinco condições × dois conjuntos de
   hiperparâmetros) e um relatório consolidado, além do CSV dos splits.

A validação contém sempre as observações reais do dataset higienizado. A
seleção de treino e validação por `source_id` impede que uma observação
retida ou as suas réplicas entrem no treino do mesmo split. Os metadados
`source_id`, `fold_id` e, quando presente, `replica_id` são removidos antes
de ajustar os modelos. A tabela de splits é mantida separadamente das features.

### Estratégias de avaliação

| Estratégia | Implementação no benchmark principal |
|---|---|
| Baseline | Dados higienizados, sem expansão nem class weights. |
| Class weights | Ponderação inversa à frequência das classes, via `class_weight="balanced"`, apenas LR e RF. |
| Zero-out | `zeroout_train_expansion()`: duas réplicas por observação de treino, com uma feature não nula distinta colocada a zero em cada réplica. |
| Gaussian Noise | `gaussian_noise_expansion()`: equilibra as classes até à dimensão da maioritária, adicionando ruído gaussiano de 5 % do desvio-padrão do treino nas primeiras sete features medidas; as três features de configuração mantêm-se. |
| SMOTE | `smote_expansion()`: equilibra as classes até à dimensão da maioritária, seleciona vizinhos na escala normalizada do treino (até cinco vizinhos) e interpola na escala original. Não é SMOTE-NC; pode gerar valores fracionários nas features discretas. |

### Expansão opcional, sem réplicas

A interface `zeroout_expansion(dataset, replication_factor=2)` permanece
disponível para compatibilidade com o fluxo anterior, preservando
`source_id`, `fold_id` e `replica_id`. O fator zero mantém apenas as
observações originais e os metadados. O fluxo principal já não pré-expande
o dataset: usa `zeroout_train_expansion` dentro do treino de cada split.
Para uma avaliação sem expansão, use o baseline, com `expansion=None`
e `class_weight=None`.

## Classificadores e avaliação

São comparados cinco classificadores:

- Regressão Logística, com normalização `StandardScaler`;
- Random Forest, com normalização `StandardScaler`;
- k-Nearest Neighbors (kNN), com normalização `StandardScaler`;
- Gaussian Naive Bayes;
- Rede neuronal (MLP), com normalização `StandardScaler`.

As configurações `DEFAULT_HYPERPARAMS` e `OPT_HYPERPARAMS` estão definidas
no script e são passadas a `compare_classifiers()` pelo parâmetro
`hyperparams`. A primeira é uma configuração de referência explícita
(não necessariamente os valores padrão da biblioteca); a segunda contém
valores fixos selecionados a partir da versão RC, sem executar uma nova
pesquisa de hiperparâmetros durante o benchmark.

| Classificador | Default | Opt |
|---|---|---|
| Regressão Logística | C=1, L2, lbfgs, max_iter=2000 | C=100, L2, lbfgs, max_iter=5000 |
| Random Forest | 100 árvores | 300 árvores |
| kNN | k=5, distância Euclidiana (p=2) | k=1, distância Manhattan (p=1) |
| Gaussian Naive Bayes | var_smoothing=1e-9 | var_smoothing=1e-8 |
| MLP | camadas (64, 32), learning_rate_init=0.001 | camada (32,), learning_rate_init=0.01 |

Os restantes parâmetros explícitos são partilhados entre as configurações:
Random Forest sem limite de profundidade, max_features="sqrt",
min_samples_leaf=1; kNN com weights="uniform"; MLP com alpha=0.0001 e
max_iter=2000. Consulte os dicionários para os valores exatos.

Cada modelo é recriado para cada split. A normalização está num pipeline,
pelo que é ajustada apenas com os dados de treino de cada split. O relatório
inclui Accuracy, Balanced Accuracy, Macro F1-score e Macro Recall, com média
e desvio-padrão amostral dos 50 splits, além de classification report e matriz
de confusão agregados a partir das previsões out-of-fold. Cada uma das 656
observações reais é avaliada uma vez por repetição (6 560 previsões no total).

O benchmark principal usa configurações fixas; não reproduz por si só a
pesquisa aninhada de hiperparâmetros, a avaliação no dataset bruto ou os
testes estatísticos e análises adicionais da versão RC. Os valores dos
relatórios não devem ser considerados equivalentes sem comparação dos
resultados e dos protocolos.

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
`kfold_classifiers_benchmark.py`. Esse CSV está incluído no repositório. O ficheiro original `fault_data.csv`
(700 observações), a lista de exclusões e a análise dos dados também são
conservados para rastreabilidade. A avaliação principal utiliza apenas as
656 observações higienizadas: foram removidas 28 duplicações e 16 amostras
com tensão de circuito aberto fisicamente incoerente. Não é necessário
repetir a avaliação no dataset bruto para executar o benchmark.
O código usa todas as colunas, exceto a última, como features, e interpreta a
última coluna como classe-alvo. O ficheiro deve estar previamente higienizado,
sem valores em falta, e as features devem estar numéricas; limpeza, imputação
e codificação de variáveis categóricas não fazem parte deste script.

## Executar

Com o CSV no local esperado:

```bash
python kfold_classifiers_benchmark.py
```

Os resultados são guardados ao lado do script:

- `kfold_results_<metodo>_<hyperparams>_YYYYMMDD_HHMMSS.txt`, onde
  `<metodo>` é `baseline`, `class_weights`, `zeroout`, `gaussian` ou
  `smote`, e `<hyperparams>` é `default` ou `opt`.
- `kfold_results_whole_YYYYMMDD_HHMMSS.txt`: reúne os dez relatórios,
  incluindo os dois baselines.
- `kfold_splits_YYYYMMDD_HHMMSS.csv`: identificação das observações
  de validação de cada split, para rastreabilidade.

Os relatórios de class weights e expansões também são apresentados no
terminal. Os nomes dos relatórios identificam a estratégia e a configuração
de hiperparâmetros.

## Data Augmentation com protocolo único (`smote_benchmark.py`)

`smote_benchmark.py` é uma implementação complementar anterior, com quatro
classificadores e protocolo próprio de comparação. Não é a execução
principal descrita acima. As estratégias avaliadas pelo script são:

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

O script complementar usa configurações próprias de modelos, estratégias
e sementes. O seu jitter não equivale ao Gaussian Noise do benchmark
principal, e as variantes SMOTE não têm o mesmo alvo de balanceamento.
Não se deve assumir igualdade dos baselines ou das réplicas entre os scripts.

```bash
python smote_benchmark.py                 # todas as estratégias, 5 × 10
python smote_benchmark.py --target 0.3    # SMOTE: classes 2 e 5 a 30 % da maioritária
python smote_benchmark.py --csv smote_summary.csv  # guarda também o resumo em CSV
```

## Utilização das funções

As funções de preparação e avaliação também podem ser chamadas a partir de
outro código:

```python
import pandas as pd

from kfold_classifiers_benchmark import (
    DEFAULT_HYPERPARAMS,
    compare_classifiers,
    prepare_dataset,
    repeated_kfold,
    zeroout_train_expansion,
)

df = pd.read_csv("fault_data_higienizado.csv")
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

dataset = prepare_dataset((X, y), stratified=True, k=5)
splits = repeated_kfold(dataset, stratified=True, k=5, n_repeats=10)

report = compare_classifiers(
    dataset,
    stratified=True,
    k=5,
    n_repeats=10,
    split_metadata=splits,
    expansion=zeroout_train_expansion,
    hyperparams=DEFAULT_HYPERPARAMS,
    hyperparams_name="default",
)
print(report, end="")
```

Para trocar a estratégia, mantenha `dataset` e `splits` e passe
`gaussian_noise_expansion`, `smote_expansion` ou `None` em `expansion`.
Para o baseline não passe class weights. Para avaliar a configuração
otimizada, use `OPT_HYPERPARAMS` e `hyperparams_name="opt"`. O mesmo
valor de `k` e `n_repeats` deve ser usado ao criar e reutilizar os splits.

A interface antiga `zeroout_expansion()` devolve um par `(X, y)`
pré-expandido; nesse caso, use `original=False` sem fornecer `expansion`,
e a validação continuará a selecionar apenas as linhas com `replica_id == 0`.
No fluxo principal, mantenha `original=True` para o dataset preparado.

## Estrutura do repositório

```text
.
├── kfold_classifiers_benchmark.py  # benchmark principal
├── smote_benchmark.py              # benchmark complementar
├── requirements.txt
├── fault_data.csv
├── fault_data_higienizado.csv
├── fault_data_exclusoes.csv
├── data_set_analysed.xlsx
├── LICENSE
├── CHANGELOG.md
└── README.md
```

Consulte [`CHANGELOG.md`](./CHANGELOG.md) para o histórico resumido da evolução
do código.
