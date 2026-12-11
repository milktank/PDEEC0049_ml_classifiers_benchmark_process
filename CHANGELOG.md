# Changelog

Registo das principais alterações ao benchmark. A comparação com a versão
preliminar considera o script `Preliminary_holdout_kfold.py` fornecido com o
projeto.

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
  mesmo fold e usa apenas observações originais na validação.
- Execução pelo terminal e gravação do relatório em `kfold_results.txt`.

### Alterado em relação à versão preliminar

- A versão preliminar comparava Holdout e K-Fold. A versão atual concentra a
  execução em K-Fold e usa os folds criados na etapa de preparação.
- A preparação agora explicita a relação entre cada observação e as suas
  réplicas, permitindo usar as réplicas apenas no treino do fold correspondente.
- Mantém como entrada o CSV higienizado com 656 observações e 10 features
  referido no script preliminar, acrescentando-lhe os metadados necessários
  para controlar folds e réplicas.

### Âmbito ainda não implementado

- A previsão de falhas iminentes por regressão linear, mencionada como objetivo
  secundário na proposta.
- Análise de importância de variáveis e implementações manuais de
  classificadores.
- A versão preliminar fornecida continha Holdout; essa opção não está
  disponível no benchmark atual.
