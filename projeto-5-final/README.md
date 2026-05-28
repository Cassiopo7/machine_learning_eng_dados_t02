# Projeto de Predição de Churn — Telecom

## Identificação

**Disciplina:** Z110 Machine learning para engenharia de dados

**Curso:** 2289 - Especialização em Engenharia de Dados

**Turma:** 02

**Alunos:**
- Fabio Hemerson Araujo de Souza - Matrícula 2519208
- Rebeca Dieb Holanda Silva - Matrícula 2519094

---

Este projeto tem como objetivo construir um pipeline completo de Machine Learning para predição de churn de clientes de telecomunicação, simulando um cenário próximo de produção.

O pipeline contempla:

- ingestão e tratamento de dados;
- análise exploratória (EDA);
- pré-processamento automatizado;
- treinamento e avaliação de modelos;
- exportação do pipeline final em `.joblib`;
- simulação de inferência via payload bruto, como em uma API real.

---

# Estrutura Esperada de Execução

Os notebooks devem ser executados na seguinte ordem:

## 1. `eda.ipynb`

Responsável por:

- carregar os dados brutos (`raw`);
- realizar limpeza e tratamento inicial;
- gerar os datasets tratados;
- salvar os dados processados para a etapa de modelagem.

A execução deste notebook é necessária antes da modelagem.

---

## 2. `model.ipynb`

Responsável por:

- carregar os dados tratados;
- construir os pipelines de pré-processamento;
- treinar e avaliar os modelos;
- exportar o pipeline final de produção em `.joblib`.

Ao final, o notebook simula um cenário de inferência em produção, recebendo um payload bruto contendo possíveis valores faltantes e dados não tratados.

Exemplo:

```python
payload_bruto = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    ...
}
```

O pipeline salvo é capaz de:

- tratar os dados automaticamente;
- imputar valores faltantes;
- aplicar encoding e scaling;
- realizar a predição final de churn.