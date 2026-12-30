# Changelog

Registo das principais alterações ao benchmark. A comparação com a versão
preliminar considera o script `Preliminary_holdout_kfold.py` fornecido com o
projeto.

## [Unreleased] - Experiências do artigo num único programa

### Adicionado

- Experiências da `RC_version` no ciclo de `kfold_classifiers_benchmark.py`:
  dataset original, nested cross-validation, dados em falta, falha de sensores,
  features físicas, etiquetas erradas e análises complementares.
- Hiperparâmetros `default`, `tuned` ou `search` em cada classificador.
- `clean_dataset()`, que reproduz `fault_data_higienizado.csv`.
- Resultados por split em CSV, teste t corrigido e ajuste de Holm.
- Opções `--only`, `--quick` e `--list`, e testes do ciclo comum.

### Alterado

- Um relatório por experiência, em vez de um por técnica.
- `test_size`, que não era usado, saiu de `compare_classifiers()`.

## [Unreleased] - Protocolo único de Data Augmentation

### Adicionado

- Estratégias `zeroout` e `jitter` em `smote_benchmark.py`, avaliadas com os
  mesmos splits (`RepeatedStratifiedKFold` 5 × 10) e o mesmo teste das
  variantes SMOTE e de `class_weight="balanced"`.
- `ReplicaAugmenter`: Zero-out aplicado dentro de cada fold (só treino) e
  ruído gaussiano só nas features contínuas.
- Ajuste de Holm dos p-valores dentro de cada modelo (coluna `p_Holm`).
- Testes: o `zeroout` reproduz `zeroout_expansion()`; o `jitter` mantém as
  features discretas, as amostras originais e as classes; ajuste de Holm.

### Alterado

- O `StandardScaler` passa a existir só em LR e kNN, como no benchmark
  original; os baselines coincidem agora com os do original. O SMOTE continua
  a procurar vizinhos com as features normalizadas e devolve as amostras na
  escala original.

## [Unreleased] - SMOTE nas classes minoritárias

### Adicionado

- `smote_benchmark.py`: SMOTE, Borderline-SMOTE e SMOTE-NC aplicados só às
  classes 2 e 5 e só ao treino de cada fold, comparados com o baseline e com
  `class_weight="balanced"` em `RepeatedStratifiedKFold` 5 × 10.
- Teste t emparelhado corrigido (Nadeau & Bengio, 2003) para a diferença de
  Macro F1 face ao baseline.
- `tests/test_smote_benchmark.py`: contagens por classe, valores discretos
  válidos no SMOTE-NC, determinismo e ausência de reamostragem na validação.
- `imbalanced-learn` e `scipy` em `requirements.txt`.

## [Unreleased] - 2026-12-11

### Adicionado

- Benchmark de quatro classificadores: Regressão Logística, Random Forest,
  kNN e Gaussian Naive Bayes.
- Métricas Accuracy, Balanced Accuracy, Macro F1-score e Macro Recall, além
  de classification report e matriz de confusão.
- `prepare_dataset()`, que atribui `source_id` e persiste o `fold_id` de cada
  observação.
- `zeroout_expansion()`, que gera réplicas Zero-out determinísticas e mantém
  classe, origem e fold. O fator pode ser zero para não criar réplicas:

  ```python
  dataset = zeroout_expansion(
      dataset,
      replication_factor=0
  )
  ```

- Validação K-Fold que mantém originais e réplicas da mesma observação no
  mesmo fold; na avaliação Zero-out, usa somente originais na validação.
- Execução sequencial dos benchmarks original e Zero-out na mesma execução,
  com os mesmos folds predefinidos, permitindo comparar os modelos sobre as
  mesmas observações de validação.
- Relatórios separados e datados para os resultados original e Zero-out.

### Alterado em relação à versão preliminar

- A versão preliminar comparava Holdout e K-Fold. A versão atual concentra a
  execução em K-Fold e usa os folds criados na etapa de preparação.
- A preparação agora explicita a relação entre cada observação e as suas
  réplicas. No benchmark Zero-out, as réplicas do conjunto de treino são
  usadas para ajustar os modelos, enquanto as observações originais dos folds
  retidos são usadas para validação.
- Mantém como entrada o CSV higienizado com 656 observações e 10 features
  referido no script preliminar, acrescentando-lhe os metadados necessários
  para controlar folds e réplicas.
- O parâmetro `original=False` exclui `replica_id` das features e seleciona
  somente observações originais para validação no benchmark com expansão.
  Os relatórios distinguem o número de linhas de entrada (que inclui réplicas)
  do número de observações avaliadas out-of-fold.

### Âmbito ainda não implementado

- A previsão de falhas iminentes por regressão linear, mencionada como objetivo
  secundário na proposta.
- Análise de importância de variáveis e implementações manuais de
  classificadores.
- A versão preliminar fornecida continha Holdout; essa opção não está
  disponível no benchmark atual.
