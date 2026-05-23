# Classificação de Dígitos Manuscritos com Machine Learning

## Universidade de Fortaleza — UNIFOR

**Curso:** Especialização em Engenharia de Dados  
**Disciplina:** Machine Learning para Engenharia de Dados  

**Projeto:** Classificação de Dígitos Manuscritos  
**Aluno:** Joabe Levi, André Parente, Lianderson Falcão

---

## 1. Visão Geral do Projeto

Este projeto tem como objetivo construir um pipeline completo de Machine Learning capaz de classificar dígitos manuscritos de 0 a 9.

O conjunto de dados utilizado foi o `load_digits`, disponibilizado pela biblioteca `scikit-learn`. Cada amostra representa uma imagem de um dígito manuscrito em escala de cinza, com dimensão de 8x8 pixels. Cada imagem é transformada em um vetor com 64 atributos numéricos, correspondentes à intensidade dos pixels.

O problema tratado é de **classificação multiclasse**, pois o modelo deve prever uma entre 10 classes possíveis: os dígitos de 0 a 9.

---

## 2. Objetivo

O objetivo principal é desenvolver um modelo preditivo robusto, reproduzível e preparado para simulação de produção, seguindo boas práticas de Engenharia de Machine Learning.

O projeto busca atender aos seguintes pontos:

- realizar análise exploratória dos dados;
- separar corretamente dados de treino e teste;
- evitar vazamento de dados;
- construir um pipeline com `Pipeline` e `ColumnTransformer`;
- comparar ao menos dois algoritmos de classificação;
- otimizar hiperparâmetros com validação cruzada;
- avaliar o modelo com métricas adequadas;
- serializar o pipeline completo com `joblib`;
- simular uma inferência em produção a partir de um payload bruto.

---

## 3. Dataset

O dataset utilizado foi o `load_digits`, da biblioteca `scikit-learn`.

Cada registro possui:

- 64 variáveis explicativas, representando os pixels da imagem;
- 1 variável alvo, chamada `target`, representando o dígito real;
- classes de 0 a 9.

### Características do dataset

- Tipo de problema: classificação multiclasse;
- Número de classes: 10;
- Formato das imagens: 8x8 pixels;
- Total de atributos: 64 pixels por imagem;
- Variável alvo: `target`.

---

## 4. Metodologia

### 4.1 Separação dos Dados

A separação entre treino e teste foi realizada logo após a carga dos dados, antes de qualquer transformação.

Foi utilizada a função `train_test_split`, com os seguintes parâmetros:

```python
test_size=0.2
random_state=42
stratify=y
```

A estratificação foi aplicada para preservar a proporção das classes nos conjuntos de treino e teste.

---

## 5. Análise Exploratória

Durante a análise exploratória, foram avaliados:

- tamanho do conjunto de dados;
- tipos das colunas;
- estatísticas descritivas;
- existência de valores nulos;
- distribuição da variável alvo;
- comportamento visual dos dados por meio de PCA.

A análise mostrou que o dataset é bem estruturado e possui distribuição equilibrada entre as classes, o que favorece o uso de métricas como acurácia e Balanced Accuracy.

O PCA foi utilizado apenas para visualização exploratória dos dados e não faz parte do pipeline final de treinamento.

---

## 6. Pré-processamento

O pré-processamento foi implementado com `ColumnTransformer`, garantindo que as transformações fossem aplicadas corretamente dentro do pipeline.

Como os atributos do dataset são numéricos, foram utilizadas as seguintes etapas:

- imputação de valores ausentes com `SimpleImputer`;
- padronização dos atributos com `StandardScaler`.

Essa abordagem evita Data Leakage, pois o pré-processador é ajustado apenas sobre os dados de treino durante o treinamento do pipeline.

---

## 7. Modelos Avaliados

Foram avaliados dois modelos de classificação:

1. **SVC — Support Vector Classifier**
2. **Random Forest Classifier**

A comparação entre os modelos foi feita utilizando a métrica **Balanced Accuracy**.

| Modelo | Balanced Accuracy |
| --- | ---: |
| SVC | 0.974762 |
| Random Forest | 0.963488 |

Ambos os modelos superaram a meta mínima de desempenho definida para o projeto, porém o modelo SVC apresentou o melhor resultado e foi escolhido como modelo final.

---

## 8. Otimização de Hiperparâmetros

Após a comparação inicial dos modelos, foi realizada a otimização de hiperparâmetros utilizando `GridSearchCV`.

A busca foi feita com validação cruzada e métrica de avaliação `balanced_accuracy`.

Essa etapa permitiu selecionar a melhor combinação de parâmetros para o modelo final, mantendo todo o processo acoplado ao pipeline de Machine Learning.

---

## 9. Avaliação do Modelo Final

O modelo final foi avaliado exclusivamente sobre o conjunto de teste, que permaneceu isolado durante o treinamento e a otimização.

### Métricas obtidas

| Métrica | Valor |
| --- | ---: |
| Accuracy | 0.9750 |
| Balanced Accuracy | 0.9748 |
| Macro Precision | 0.9760 |
| Macro Recall | 0.9748 |
| Macro F1-Score | 0.9748 |
| Weighted F1-Score | 0.9749 |

A métrica alvo do projeto era obter **Balanced Accuracy superior a 0.90**.

O modelo final alcançou aproximadamente **0.9748**, superando a meta com folga.

---

## 10. Análise dos Resultados

O modelo apresentou desempenho excelente na classificação dos dígitos manuscritos.

As classes 0, 2 e 3 tiveram desempenho perfeito, com precision, recall e F1-score iguais a 1.00.

As pequenas quedas de desempenho ocorreram principalmente nos dígitos 7, 8 e 9, que podem apresentar maior semelhança visual com outros dígitos manuscritos.

A matriz de confusão demonstrou que a maior parte das predições ficou concentrada na diagonal principal, indicando alto número de acertos e poucos erros de classificação.

---

## 11. Serialização do Modelo

O pipeline final foi serializado utilizando a biblioteca `joblib`.

O arquivo gerado foi:

```text
pipeline_digitos.joblib
```

Esse arquivo contém o pipeline completo, incluindo:

- pré-processador;
- imputador;
- escalador;
- modelo final treinado.

A serialização permite reutilizar o modelo em cenários de inferência sem a necessidade de repetir o treinamento.

---

## 12. Simulação de Produção

Foi implementada uma função de predição capaz de receber um payload bruto no formato de dicionário Python.

A função realiza os seguintes passos:

1. carrega o pipeline salvo com `joblib`;
2. converte o payload em um `DataFrame` com uma linha;
3. aplica automaticamente as transformações do pipeline;
4. retorna o dígito previsto pelo modelo.

Também foi realizado um teste com payload contendo valores faltantes simulados, validando a robustez da função de inferência.

---

## 13. Estrutura dos Arquivos

```text
.
├── ML-EngDados.ipynb
├── pipeline_digitos.joblib
└── README.md
```

### Descrição dos arquivos

| Arquivo | Descrição |
| --- | --- |
| `ML-EngDados.ipynb` | Notebook principal do projeto, contendo análise exploratória, treinamento, avaliação e simulação de produção. |
| `pipeline_digitos.joblib` | Pipeline final serializado com pré-processamento e modelo treinado. |
| `README.md` | Documento explicativo do projeto. |

---

## 14. Tecnologias Utilizadas

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

---

## 15. Como Executar o Projeto

### 1. Criar ambiente virtual

```bash
python -m venv venv
```

### 2. Ativar o ambiente virtual

No Linux ou macOS:

```bash
source venv/bin/activate
```

No Windows:

```bash
venv\Scripts\activate
```

### 3. Instalar as dependências

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter
```

### 4. Executar o notebook

```bash
jupyter notebook
```

Abra o arquivo:

```text
ML-EngDados.ipynb
```

E execute todas as células do início ao fim.

---

## 16. Exemplo de Inferência

Após o treinamento e a serialização do pipeline, é possível carregar o modelo salvo e realizar predições com novos dados.

Exemplo simplificado:

```python
import joblib
import pandas as pd

pipeline = joblib.load("pipeline_digitos.joblib")

payload = {
    "pixel_0_0": 0.0,
    "pixel_0_1": 0.0,
    "pixel_0_2": 5.0,
    "pixel_0_3": 13.0,
    "pixel_0_4": 9.0,
    "pixel_0_5": 1.0,
    "pixel_0_6": 0.0,
    "pixel_0_7": 0.0
}

entrada = pd.DataFrame([payload])
predicao = pipeline.predict(entrada)

print(predicao)
```

No projeto completo, o payload contém os 64 pixels necessários para representar a imagem do dígito.

---

## 17. Conclusão

O projeto atingiu o objetivo proposto ao construir um pipeline completo de Machine Learning para classificação de dígitos manuscritos.

O modelo final obteve **Balanced Accuracy de aproximadamente 97,48%**, superando a meta mínima de 90%. Além disso, o uso de `Pipeline`, `ColumnTransformer` e `joblib` tornou a solução mais organizada, reproduzível e próxima de um cenário real de produção.

A simulação de inferência demonstrou que o modelo salvo consegue receber dados brutos, aplicar automaticamente o pré-processamento necessário e retornar a predição final de forma robusta.

---

## 18. Resultado Final

| Item | Status |
| --- | :---: |
| Análise exploratória | Concluída |
| Separação treino/teste | Concluída |
| Pipeline com pré-processamento | Concluído |
| Comparação entre modelos | Concluída |
| Otimização de hiperparâmetros | Concluída |
| Avaliação com métricas | Concluída |
| Serialização com joblib | Concluída |
| Simulação de produção | Concluída |

**Status final:** Projeto concluído com sucesso.
