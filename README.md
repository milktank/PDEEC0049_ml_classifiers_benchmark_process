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

O benchmark está implementado em [`kfold_classifiers_benchmark.py`](./kfold_classifiers_benchmark.py)
e executa as seguintes etapas:

1. Lê o CSV higienizado.
2. `prepare_dataset()` cria um `source_id` único para cada observação e atribui
   um `fold_id` usando K-Fold estratificado por omissão (5 folds, embaralhados,
   `random_state=42`).
3. `zeroout_expansion()` pode gerar versões Zero-out das observações. Cada
   versão mantém a classe, o `source_id` e o `fold_id`, recebe um `replica_id`
   e tem uma feature elegível substituída por zero.
4. `compare_classifiers()` treina e avalia os modelos usando os folds
   preparados. As observações de validação são apenas as originais
   (`replica_id == 0`); originais e réplicas da mesma fonte permanecem no
   mesmo fold, evitando que uma réplica de uma observação de validação entre
   no treino.
5. Escreve o relatório no terminal e em `kfold_results.txt`.

Os metadados `source_id`, `fold_id` e `replica_id` são removidos antes do
treino; não são usados como features pelos modelos.

### Expansão opcional, sem réplicas

Por omissão, `zeroout_expansion()` usa `replication_factor=2`: são criadas duas
réplicas Zero-out por observação original. Para executar novamente o benchmark
**sem introduzir réplicas**, basta definir o fator como zero:

```python
dataset = zeroout_expansion(
    dataset,
    replication_factor=0
)
```

Nesse caso, a função mantém as observações originais e os metadados necessários
ao K-Fold, sem criar cópias Zero-out. Para alterar a execução direta pelo
terminal, substitua `replication_factor=2` por `replication_factor=0` na
chamada correspondente dentro de `main()`.

## Classificadores e avaliação

São comparados quatro classificadores:

- Regressão Logística, com normalização `StandardScaler`;
- Random Forest;
- k-Nearest Neighbors (kNN), com normalização `StandardScaler`;
- Gaussian Naive Bayes.

Cada modelo é recriado para cada fold. A normalização está num pipeline, pelo
que é ajustada apenas com os dados de treino de cada fold. O relatório inclui
Accuracy, Balanced Accuracy, Macro F1-score e Macro Recall, com média e desvio
padrão amostral entre folds, além de um classification report e uma matriz de
confusão calculados a partir das previsões out-of-fold das observações
originais.

## Requisitos e dados

É necessário Python 3 e as bibliotecas NumPy, pandas e scikit-learn. Instale-as
no ambiente Python ativo com:

```bash
python -m pip install numpy pandas scikit-learn
```

O script espera encontrar `fault_data_higienizado.csv` na mesma pasta que
`kfold_classifiers_benchmark.py`. Esse CSV não está incluído neste repositório.
O código usa todas as colunas, exceto a última, como features, e interpreta a
última coluna como classe-alvo. O ficheiro deve estar previamente higienizado,
sem valores em falta, e as features devem estar numéricas; limpeza, imputação
e codificação de variáveis categóricas não fazem parte deste script.

## Executar

Com o CSV no local esperado:

```bash
python kfold_classifiers_benchmark.py
```

O relatório é apresentado no terminal e guardado em `kfold_results.txt`, ao
lado do script.

## Utilização das funções

As funções de preparação e avaliação também podem ser chamadas a partir de
outro código:

```python
import pandas as pd

from kfold_classifiers_benchmark import (
    compare_classifiers,
    prepare_dataset,
    zeroout_expansion,
)

df = pd.read_csv("fault_data_higienizado.csv")
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

dataset = prepare_dataset((X, y), stratified=True, k=5)
dataset = zeroout_expansion(dataset, replication_factor=0)
report = compare_classifiers(dataset, stratified=True, k=5)
print(report, end="")
```

`prepare_dataset()` e `zeroout_expansion()` devolvem um par `(X, y)`. O
resultado de `prepare_dataset()` deve ser passado à expansão, mesmo quando o
fator de replicação é zero, pois o benchmark usa os metadados de origem e fold
criados nessa etapa. O valor de `k` passado a `compare_classifiers()` deve
corresponder ao usado na preparação.

## Estrutura do repositório

```text
.
├── kfold_classifiers_benchmark.py
├── LICENSE
├── README.md
└── fault_data_higienizado.csv  # fornecido localmente; não incluído no Git
```

Consulte [`CHANGELOG.md`](./CHANGELOG.md) para o histórico resumido da evolução
do código.
