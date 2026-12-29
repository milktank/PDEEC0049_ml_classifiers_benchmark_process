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
3. Executa primeiro o benchmark de referência, apenas com as observações
   originais.
4. `zeroout_expansion()` gera versões Zero-out para o segundo benchmark. Cada
   réplica mantém a classe, o `source_id` e o `fold_id`, recebe um `replica_id`
   e tem uma feature elegível substituída por zero.
5. Executa o benchmark Zero-out nos mesmos folds: as réplicas das observações
   de treino são incluídas no treino, mas a validação contém apenas observações
   originais (`replica_id == 0`). Assim, a comparação usa as mesmas observações
   de validação e nenhuma réplica de uma observação de validação entra no
   treino.
6. Guarda relatórios separados, com timestamp, para o benchmark original e o
   Zero-out. O relatório Zero-out também é apresentado no terminal.

Os metadados `source_id`, `fold_id` e `replica_id` são removidos antes do
treino; não são usados como features pelos modelos. O relatório Zero-out
distingue a quantidade de linhas de entrada (incluindo réplicas) da quantidade
de observações originais avaliadas out-of-fold.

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

Os relatórios são guardados ao lado do script em ficheiros com timestamp:
`kfold_results_original_YYYYMMDD_HHMMSS.txt` e
`kfold_results_zeroout_YYYYMMDD_HHMMSS.txt`.

## Data Augmentation com protocolo único (`smote_benchmark.py`)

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
report = compare_classifiers(
    dataset,
    stratified=True,
    k=5,
    original=False,
)
print(report, end="")
```

`prepare_dataset()` e `zeroout_expansion()` devolvem um par `(X, y)`. O
resultado de `prepare_dataset()` deve ser passado à expansão, mesmo quando o
fator de replicação é zero, pois o benchmark usa os metadados de origem e fold
criados nessa etapa. Use `original=False` para o conjunto passado por
`zeroout_expansion()`: essa opção exclui `replica_id` das features e mantém
apenas as observações originais na validação. O valor de `k` passado a
`compare_classifiers()` deve corresponder ao usado na preparação.

## Estrutura do repositório

```text
.
├── kfold_classifiers_benchmark.py
├── smote_benchmark.py
├── tests/
├── LICENSE
├── README.md
└── fault_data_higienizado.csv  # fornecido localmente; não incluído no Git
```

Consulte [`CHANGELOG.md`](./CHANGELOG.md) para o histórico resumido da evolução
do código.
