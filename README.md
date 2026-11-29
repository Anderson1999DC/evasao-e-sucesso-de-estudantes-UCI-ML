# Previsão de Evasão e Sucesso Acadêmico de Estudantes

### EDA · Classificação Multiclasse · Gradient Boosting · SMOTE · Validação Cruzada · FastAPI · Docker · Deploy

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-deployed-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Status](https://img.shields.io/badge/API-online-28a745?style=for-the-badge)](https://evasao-e-sucesso-de-estudantes-uci-ml.onrender.com/)

> Análise exploratória e modelo de classificação multiclasse para antecipar o desfecho de estudantes de ensino superior
> (Desistente, Matriculado ou Graduado), com escolha do modelo por validação cruzada estratificada

**[Acessar interface interativa](https://evasao-e-sucesso-de-estudantes-uci-ml.onrender.com/)** | **[Documentação da API](https://evasao-e-sucesso-de-estudantes-uci-ml.onrender.com/docs)**

---

## Índice

- [Contexto](#contexto)
- [Objetivos](#objetivos)
- [Perguntas de Negócio](#perguntas-de-negócio)
- [Pipeline do Projeto](#pipeline-do-projeto)
- [Tecnologias](#tecnologias-utilizadas)
- [Dataset](#dataset)
- [Análise Exploratória](#análise-exploratória)
- [Machine Learning](#machine-learning)
- [Principais Resultados](#principais-resultados)
- [API em Produção](#api-em-produção)
- [Estrutura do Repositório](#estrutura-do-repositório)
- [Autor](#autor)

---

## Contexto

Projeto de classificação multiclasse para universidades. Usei dados demográficos, socioeconômicos e de desempenho acadêmico para prever se cada estudante vai desistir, continuar matriculado ou se formar, permitindo que a instituição antecipe com os alunos em risco. O modelo funciona como uma camada de triagem para a equipe.

| Etapa | Descrição |
| --- | --- |
| **EDA orientada** | Variáveis demográficas, socioeconômicas, macroeconômicas e acadêmicas vs. desfecho |
| **Encoding** | OneHotEncoder com drop='if_binary' |
| **Modelagem** | Random Forest e Gradient Boosting, com e sem SMOTE |
| **Validação** | Validação cruzada estratificada de 5 folds, com SMOTE dentro do pipeline |
| **Deploy** | API REST com FastAPI + Docker + Render |

---

## Objetivos

- Identificar o que está associado à evasão
- Comparar Random Forest e Gradient Boosting, tratando o desbalanceamento com SMOTE sem vazar dados
- Escolher o modelo final com validação cruzada e teste em dados não vistos anteriormente
- Publicar uma API REST com FastAPI e Docker

---

## Perguntas de Negócio

| # | Hipótese |
| --- | --- |
| 1 | Idade e sexo influenciam o desfecho? |
| 2 | Migração, ser estrangeiro ou ter necessidades especiais influenciam? |
| 3 | Dívidas e taxas de matrícula em atraso influenciam? |
| 4 | Ser bolsista influencia? |
| 5 | Desemprego, inflação e PIB influenciam? |
| 6 | Curso e turno influenciam? |
| 7 | Notas e aprovações no 1º e 2º semestre influenciam? |

---

## Pipeline do Projetov

```mermaid
flowchart TD
    A(["Dataset<br/>4.424 estudantes · 28 colunas"]) --> B["EDA orientada"]
    B --> C["Encoding<br/>OneHotEncoder"]
    C --> D["Split estratificado<br/>Treino · Validação · Teste"]
    D --> E["Modelos base<br/>Random Forest · Gradient Boosting"]
    E --> F["SMOTE<br/>no treino"]
    F --> G["Validação cruzada<br/>5 folds"]
    G --> H["Gradient Boosting<br/>Modelo escolhido"]
    H --> I["API REST<br/>FastAPI · Docker"]
    I --> J(["Deploy<br/>Render · Link público"])

    style A fill:#4A90D9,color:#fff,stroke:none
    style J fill:#28a745,color:#fff,stroke:none
    style B fill:#6C757D,color:#fff,stroke:none
    style C fill:#6C757D,color:#fff,stroke:none
    style D fill:#6C757D,color:#fff,stroke:none
    style E fill:#6C757D,color:#fff,stroke:none
    style F fill:#6C757D,color:#fff,stroke:none
    style G fill:#6C757D,color:#fff,stroke:none
    style H fill:#9C7A3C,color:#fff,stroke:none
    style I fill:#6C757D,color:#fff,stroke:none
```

---

## Tecnologias Utilizadas

| Tecnologia | Uso no Projeto |
| --- | --- |
| **Python / Pandas** | Linguagem do projeto e manipulação dos dados |
| **Scikit-learn** | Treinamento de modelos, OneHotEncoder, validação cruzada e métricas |
| **Imbalanced-learn** | SMOTE e pipeline de balanceamento |
| **Matplotlib / Seaborn** | Visualizações |
| **FastAPI** | API REST para servir o modelo |
| **Docker / Render** | Containerização e hospedagem |

---

## Dataset

**Fonte:** [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) (UCI Machine Learning Repository).

| Característica | Detalhe |
| --- | --- |
| Volume | 4.424 estudantes, 17 cursos, anos letivos 2008/2009 a 2018/2019 |
| Variável alvo | Target (Desistente, Matriculado ou Graduado) |
| Features | 27 colunas, sem valores nulos |

| Grupo | Colunas |
| --- | --- |
| **Demográficas** | Estado civil, migração, sexo, idade na matrícula, estrangeiro, necessidades especiais |
| **Socioeconômicas** | Devedor, taxas de matrícula em dia, bolsista |
| **Macroeconômicas** | Taxa de desemprego, taxa de inflação, PIB |
| **Acadêmicas** | Curso, período, qualificação prévia e desempenho no 1º e 2º semestre (6 colunas por semestre) |

---

## Análise Exploratória

### Distribuição da Variável Alvo

![Distribuição do alvo](assets/distribuicao_var_alvo.png)
> Classes desbalanceadas: 49,9% Graduado, 32,1% Desistente e 17,9% Matriculado.

### Curso e Evasão

![Curso x Target](assets/estudante_por_curso_x_alvo.png)
> Maior evasão em Biocombustíveis de 66,7%, Zootecnia de 55,3% e Engenharia da Computação com 54,1%; menor em Enfermagem com 15,4%. A evasão é maior no período noturno.

### Bolsa e Situação Financeira

![Bolsista x Target](assets/bolsista_x_alvo.png)
> Bolsistas desistem em 12,2% dos casos contra 38,7% dos não bolsistas. Com taxas de matrícula em atraso, a evasão chega a 86,6%.

### Desempenho Acadêmico

![Notas x Target](assets/notas_disciplinas_1semestre_x_alvo.png)
> Desistentes têm as menores notas no 1º semestre (mediana 10,9 vs. 13,0 dos graduados) e aprovam em média 1,9 disciplinas no 2º semestre, contra 6,2 dos graduados.

---

## Machine Learning

Divisão estratificada: 15% teste com 664 estudantes e, do restante, 25% validação 940.

### Comparação de Modelos (validação)

| Modelo | Acurácia | Macro F1 | Recall Desistente | Recall Matriculado |
| --- | --- | --- | --- | --- |
| Random Forest sem limite | 0.77 (overfitting: 99,8% no treino) | 0.69 | 0.76 | 0.34 |
| Random Forest (`max_depth=10`) | 0.77 | 0.67 | 0.77 | 0.26 |
| Gradient Boosting | 0.77 | 0.69 | 0.76 | 0.35 |
| Random Forest + SMOTE | 0.76 | 0.69 | 0.75 | 0.43 |
| Random Forest (`max_depth=10`) + SMOTE | 0.76 | 0.70 | 0.72 | 0.49 |
| **Gradient Boosting + SMOTE (escolhido)** | 0.77 | **0.71** | 0.74 | 0.47 |

### Validação Cruzada (5 folds, SMOTE dentro do pipeline)

| Modelo | Recall ponderado (média) | Desvio-padrão |
| --- | --- | --- |
| Random Forest (`max_depth=10`) + SMOTE | 0.749 | 0.017 |
| **Gradient Boosting + SMOTE** | **0.764** | **0.011** |

### Modelo Escolhido: Gradient Boosting com SMOTE

Teve a maior média e a menor variação na validação cruzada. O SMOTE elevou o recall da classe minoritária (Matriculado) sem perder acurácia geral.

### Resultado no Conjunto de Teste

| Classe | Precisão | Recall | F1 | Suporte |
| --- | --- | --- | --- | --- |
| Desistente | 0.83 | 0.76 | 0.79 | 213 |
| Graduado | 0.82 | 0.87 | 0.85 | 332 |
| Matriculado | 0.50 | 0.49 | 0.49 | 119 |
| **Acurácia / Macro F1** | | | **0.77 / 0.71** | 664 |

![Matriz de confusão](assets/matriz_confusao_final.png)
> Matriculado é a classe mais difícil: é confundida com Graduado, por que quem ainda cursa se parece com quem já se formou.

---

## Principais Resultados

| # | Fator | Insight |
| --- | --- | --- |
| 1 | **Taxas e dívidas** | Taxas em atraso: 86,6% desistem; devedores: 62,0% |
| 2 | **Desempenho no 2º semestre** | Desistentes aprovam 1,9 disciplinas em média, contra 6,2 dos graduados |
| 3 | **Bolsa de estudos** | 12,2% de evasão entre bolsistas vs. 38,7% entre não bolsistas |
| 4 | **Curso, turno e sexo** | Biocombustíveis, Zootecnia e Eng. da Computação lideram; noturno e homens evadem mais |
| 5 | **Desemprego, inflação e PIB** | Diferenças discretas, sem padrão forte |

**Aplicações do modelo:**

- Triar alunos em risco para acompanhamento preventivo
- Priorizar contato com estudantes com taxas em atraso e baixo desempenho no 1º semestre
- Investigar as causas da evasão nos cursos mais críticos
- Usar como apoio à decisão humana: o recall de Desistente é 0.76, então cerca de 1 em 4 não é capturado

---

## API 

### Interface 

![Interface do Modelo (parte 1)](assets/interface_interativa.png)
![Interface do Modelo (parte 2)](assets/interface_interativa_2.png)
> Acesse em: **[https://evasao-e-sucesso-de-estudantes-uci-ml.onrender.com/](https://evasao-e-sucesso-de-estudantes-uci-ml.onrender.com/)**

### Documentação da API

![Documentação da API](assets/API.png)
> Documentação completa em: **[https://evasao-e-sucesso-de-estudantes-uci-ml.onrender.com/docs](https://evasao-e-sucesso-de-estudantes-uci-ml.onrender.com/docs)**

### Exemplo de Requisição

```bash
curl -X POST https://evasao-e-sucesso-de-estudantes-uci-ml.onrender.com/prever \
  -H "Content-Type: application/json" \
  -d '{
    "Idade na matrícula": 19,
    "Taxa de desemprego": 10.8,
    "Taxa de inflação": 1.4,
    "PIB": 1.74,
    "disciplinas 1º semestre (creditadas)": 0,
    "disciplinas 1º semestre (matriculadas)": 6,
    "disciplinas 1º semestre (avaliações)": 6,
    "disciplinas 1º semestre (aprovadas)": 6,
    "disciplinas 1º semestre (notas)": 13.5,
    "disciplinas 1º semestre (sem avaliações)": 0,
    "disciplinas 2º semestre (creditadas)": 0,
    "disciplinas 2º semestre (matriculadas)": 6,
    "disciplinas 2º semestre (avaliações)": 6,
    "disciplinas 2º semestre (aprovadas)": 6,
    "disciplinas 2º semestre (notas)": 13.0,
    "disciplinas 2º semestre (sem avaliações)": 0,
    "Migração": "Não",
    "Sexo": "Feminino",
    "Estrangeiro": "Não",
    "Necessidades educacionais especiais": "Não",
    "Devedor": "Não",
    "Taxas de matrícula em dia": "Sim",
    "Bolsista": "Não",
    "Período": "Diurno",
    "Estado civil": "Solteiro",
    "Curso": "Enfermagem",
    "Qualificação prévia": "Educação secundária"
  }'
```

### Resposta (exemplo ilustrativo)

```json
{
  "previsao": "Graduado",
  "probabilidades": {
    "Desistente": 0.0612,
    "Graduado": 0.8704,
    "Matriculado": 0.0684
  }
}
```

### Endpoints Disponíveis

| Método | Endpoint | Descrição |
| --- | --- | --- |
| `GET` | `/` | Interface interativa |
| `GET` | `/docs` | Documentação Swagger |
| `POST` | `/prever` | Previsão do desfecho do estudante |

---

## Estrutura do Repositório

```
evasao-e-sucesso-de-estudantes-UCI-ML/
│
├── app/
│   ├── main.py                            # API FastAPI
│   ├── modelo_evasao_gb.pkl               # Gradient Boosting treinado
│   └── encoder_evasao.pkl                 # Encoder das variáveis categóricas
│
├── assets/                                # Gráficos da EDA, matriz de confusão e prints
│
├── data/
│   └── dados_estudantes.csv               # Dataset
│
├── notebooks/
│   └── projeto_evazao_de_estudantes.ipynb # Notebook do projeto
│
├── static/
│   └── index.html                         # Interface 
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Autor

<a href="https://github.com/Anderson1999DC">
  <img src="https://github.com/Anderson1999DC.png" width="100" style="border-radius:50%">
</a>

**Anderson Coelho**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/anderson-coelho-42671634a/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Anderson1999DC)
