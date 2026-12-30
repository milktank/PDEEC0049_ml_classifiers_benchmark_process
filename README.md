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
K-Fold repetida. A proposta também menciona a previsão de falhas iminentes por
regressão linear como objetivo secundário; essa funcionalidade ainda não está
implementada. Os classificadores são os estimadores do scikit-learn.

## Arquitetura e fluxo

O benchmark está todo em [`kfold_classifiers_benchmark.py`](./kfold_classifiers_benchmark.py):

1. Lê o CSV higienizado.
2. `prepare_dataset()` cria um `source_id` único para cada observação.
3. `repeated_kfold()` cria uma única vez os 50 splits estratificados (5 folds ×
   10 repetições, `random_state=42`), usados por todas as execuções.
4. `main()` chama `compare_classifiers()` uma vez por técnica. Em cada split, a
   técnica é aplicada, cada classificador é treinado e a validação é feita com
   as mesmas observações.
5. Cada bloco guarda o seu relatório, com timestamp, ao lado do script.

`compare_classifiers()` recebe a técnica por argumento:

| Argumento | O que altera | Funções |
|---|---|---|
| `class_weight` | Peso das classes em Logistic Regression e Random Forest | |
| `expansion` | Só o treino de cada split | `zeroout_train_expansion`, `gaussian_noise_expansion`, `smote_expansion`, `original_dataset_expansion`, `label_noise_expansion` |
| `degradation` | O treino e/ou a validação de cada split | `missing_data`, `sensor_failure` |
| `hyperparameters` | `"tuned"` (fixos), `"default"` ou `"search"` (procura em cada split) | |

`physics_features()` acrescenta quatro features calculadas linha a linha ao
dataset, antes de `compare_classifiers()`.

## Ordem de execução e relatórios

| Bloco de `main()` | Relatório | Hiperparâmetros |
|---|---|---|
| Referência | `kfold_results_original_*.txt` | fixos |
| Class weights | `kfold_results_class_weights_*.txt` | fixos |
| Zero-out | `kfold_results_zeroout_*.txt` | fixos |
| Ruído gaussiano | `kfold_results_gaussian_*.txt` | fixos |
| SMOTE | `kfold_results_smote_*.txt` | fixos |
| Referência, dataset original e as mesmas quatro técnicas | `kfold_results_default_*.txt` | por omissão |
| Dados em falta (5 a 30 %, quatro imputações) | `kfold_results_missing_data_*.txt` | fixos |
| Falha de sensores | `kfold_results_sensor_failure_*.txt` | fixos |
| Features físicas | `kfold_results_physics_features_*.txt` | fixos |
| Etiquetas erradas (5, 10 e 20 %) | `kfold_results_label_noise_*.txt` | fixos |
| Procura de hiperparâmetros | `kfold_results_search_*.txt` | procura |

`kfold_results_whole_*.txt` junta os relatórios das técnicas e
`kfold_splits_*.csv` guarda as observações de validação de cada split.

## Classificadores e avaliação

São comparados cinco classificadores: Logistic Regression, Random Forest,
k-Nearest Neighbors (kNN), Gaussian Naive Bayes e uma rede neuronal (MLP). Os
dados em falta, os sensores, as features físicas e as etiquetas erradas são
avaliados com Random Forest e Logistic Regression.

Cada modelo é recriado para cada split. A normalização, a imputação e a procura
de hiperparâmetros aprendem só com o treino. O relatório inclui Accuracy,
Balanced Accuracy, Macro F1-score, Macro Recall e o recall de Shading/Soiling
(a classe mais rara), com média e desvio-padrão amostral entre splits, além de um
classification report e uma matriz de confusão.

Os hiperparâmetros fixos são os mais escolhidos na procura, feita sobre os
mesmos 50 splits. Os resultados que os usam podem ser ligeiramente otimistas.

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

## Executar

```bash
python kfold_classifiers_benchmark.py
```

A execução completa é demorada. O último bloco, a procura de hiperparâmetros,
é o mais lento. Para uma verificação rápida, reduza `N_REPEATS` no início do
ficheiro.

## Estrutura do repositório

```text
.
├── kfold_classifiers_benchmark.py
├── fault_data.csv               # 700 observações originais
├── fault_data_higienizado.csv   # 656 observações usadas no benchmark
├── fault_data_exclusoes.csv     # as 44 linhas retiradas e o motivo
├── requirements.txt
├── CHANGELOG.md
├── LICENSE
└── README.md
```

Consulte [`CHANGELOG.md`](./CHANGELOG.md) para o histórico resumido da evolução
do código.
