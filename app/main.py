from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
import pickle
import pandas as pd

app = FastAPI(title="API Previsão de Evasão Escolar")

with open("modelo_evasao_gb.pkl", "rb") as f:
    modelo = pickle.load(f)
with open("encoder_evasao.pkl", "rb") as f:
    encoder = pickle.load(f)

# Colunas categóricas originais 
colunas_categoricas = [
    'Migração', 'Sexo', 'Estrangeiro', 'Necessidades educacionais especiais',
    'Devedor', 'Taxas de matrícula em dia', 'Bolsista', 'Período',
    'Estado civil', 'Curso', 'Qualificação prévia'
]

# Colunas usadas no treino 
colunas_modelo = [
    'Idade na matrícula', 'Taxa de desemprego', 'Taxa de inflação', 'PIB',
    'disciplinas 1º semestre (creditadas)', 'disciplinas 1º semestre (matriculadas)',
    'disciplinas 1º semestre (avaliações)', 'disciplinas 1º semestre (aprovadas)',
    'disciplinas 1º semestre (notas)', 'disciplinas 1º semestre (sem avaliações)',
    'disciplinas 2º semestre (creditadas)', 'disciplinas 2º semestre (matriculadas)',
    'disciplinas 2º semestre (avaliações)', 'disciplinas 2º semestre (aprovadas)',
    'disciplinas 2º semestre (notas)', 'disciplinas 2º semestre (sem avaliações)',
    'Migração_Sim', 'Sexo_Masculino', 'Estrangeiro_Sim',
    'Necessidades educacionais especiais_Sim', 'Devedor_Sim',
    'Taxas de matrícula em dia_Sim', 'Bolsista_Sim', 'Período_Noturno',
    'Estado civil_Casado', 'Estado civil_Divorciado',
    'Estado civil_Legalmente Separado', 'Estado civil_Solteiro',
    'Estado civil_União Estável', 'Estado civil_Viúvo',
    'Curso_Agronomia', 'Curso_Animação e Design Multimídia',
    'Curso_Design de Comunicação', 'Curso_Educação Básica', 'Curso_Enfermagem',
    'Curso_Enfermagem Veterinária', 'Curso_Engenharia da computação',
    'Curso_Gestão', 'Curso_Gestão (noturno)',
    'Curso_Gestão de Publicidade e Marketing', 'Curso_Jornalismo e Comunicação',
    'Curso_Odontologia', 'Curso_Serviço Social', 'Curso_Serviço Social (noturno)',
    'Curso_Tecnologias de Produção de Biocombustíveis', 'Curso_Turismo',
    'Curso_Zootecnia',
    'Qualificação prévia_10º ano de escolaridade',
    'Qualificação prévia_10º ano de escolaridade - não concluído',
    'Qualificação prévia_11º ano de escolaridade - não concluído',
    'Qualificação prévia_12º ano de escolaridade - não concluído',
    'Qualificação prévia_Curso de especialização tecnológica',
    'Qualificação prévia_Curso técnico superior profissional',
    'Qualificação prévia_Educação básica 2º ciclo (6º/7º/8º ano) ou equivalente',
    'Qualificação prévia_Educação básica 3º ciclo (9º/10º/11º ano) ou equivalente',
    'Qualificação prévia_Educação secundária',
    'Qualificação prévia_Educação superior - bacharelado',
    'Qualificação prévia_Educação superior - doutorado',
    'Qualificação prévia_Educação superior - licenciatura',
    'Qualificação prévia_Educação superior - licenciatura (1º ciclo)',
    'Qualificação prévia_Educação superior - mestrado',
    'Qualificação prévia_Educação superior - mestrado (2º ciclo)',
    'Qualificação prévia_Frequência de educação superior',
    'Qualificação prévia_Outro - 11º ano de escolaridade',
]


class AlunoInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    # Numéricas 
    idade_na_matricula: float = Field(alias="Idade na matrícula")
    taxa_desemprego: float = Field(alias="Taxa de desemprego")
    taxa_inflacao: float = Field(alias="Taxa de inflação")
    pib: float = Field(alias="PIB")
    disc_1_creditadas: float = Field(alias="disciplinas 1º semestre (creditadas)")
    disc_1_matriculadas: float = Field(alias="disciplinas 1º semestre (matriculadas)")
    disc_1_avaliacoes: float = Field(alias="disciplinas 1º semestre (avaliações)")
    disc_1_aprovadas: float = Field(alias="disciplinas 1º semestre (aprovadas)")
    disc_1_notas: float = Field(alias="disciplinas 1º semestre (notas)")
    disc_1_sem_avaliacoes: float = Field(alias="disciplinas 1º semestre (sem avaliações)")
    disc_2_creditadas: float = Field(alias="disciplinas 2º semestre (creditadas)")
    disc_2_matriculadas: float = Field(alias="disciplinas 2º semestre (matriculadas)")
    disc_2_avaliacoes: float = Field(alias="disciplinas 2º semestre (avaliações)")
    disc_2_aprovadas: float = Field(alias="disciplinas 2º semestre (aprovadas)")
    disc_2_notas: float = Field(alias="disciplinas 2º semestre (notas)")
    disc_2_sem_avaliacoes: float = Field(alias="disciplinas 2º semestre (sem avaliações)")

    # Categóricas 
    migracao: Literal["Sim", "Não"] = Field(alias="Migração")
    sexo: Literal["Masculino", "Feminino"] = Field(alias="Sexo")
    estrangeiro: Literal["Sim", "Não"] = Field(alias="Estrangeiro")
    necessidades_educacionais_especiais: Literal["Sim", "Não"] = Field(
        alias="Necessidades educacionais especiais")
    devedor: Literal["Sim", "Não"] = Field(alias="Devedor")
    taxas_matricula_em_dia: Literal["Sim", "Não"] = Field(alias="Taxas de matrícula em dia")
    bolsista: Literal["Sim", "Não"] = Field(alias="Bolsista")
    periodo: Literal["Diurno", "Noturno"] = Field(alias="Período")
    estado_civil: Literal[
        "Solteiro", "Casado", "Divorciado", "União Estável",
        "Legalmente Separado", "Viúvo"
    ] = Field(alias="Estado civil")
    curso: Literal[
        "Agronomia", "Animação e Design Multimídia", "Design de Comunicação",
        "Educação Básica", "Enfermagem", "Enfermagem Veterinária",
        "Engenharia da computação", "Gestão", "Gestão (noturno)",
        "Gestão de Publicidade e Marketing", "Jornalismo e Comunicação",
        "Odontologia", "Serviço Social", "Serviço Social (noturno)",
        "Tecnologias de Produção de Biocombustíveis", "Turismo", "Zootecnia"
    ] = Field(alias="Curso")
    qualificacao_previa: Literal[
        "10º ano de escolaridade", "10º ano de escolaridade - não concluído",
        "11º ano de escolaridade - não concluído",
        "12º ano de escolaridade - não concluído",
        "Curso de especialização tecnológica",
        "Curso técnico superior profissional",
        "Educação básica 2º ciclo (6º/7º/8º ano) ou equivalente",
        "Educação básica 3º ciclo (9º/10º/11º ano) ou equivalente",
        "Educação secundária", "Educação superior - bacharelado",
        "Educação superior - doutorado", "Educação superior - licenciatura",
        "Educação superior - licenciatura (1º ciclo)",
        "Educação superior - mestrado", "Educação superior - mestrado (2º ciclo)",
        "Frequência de educação superior", "Outro - 11º ano de escolaridade"
    ] = Field(alias="Qualificação prévia")


@app.post("/prever")
def prever(aluno: AlunoInput):
    # Reconstrói o dict com os nomes originais das colunas 
    dados_dict = aluno.model_dump(by_alias=True)
    df = pd.DataFrame([dados_dict])

    df_cat_encoded = pd.DataFrame(
        encoder.transform(df[colunas_categoricas]).toarray(),
        columns=encoder.get_feature_names_out(colunas_categoricas),
        index=df.index
    )
    df_final = pd.concat([df.drop(columns=colunas_categoricas), df_cat_encoded], axis=1)

    # Garante a mesma ordem de colunas do treino, preenchendo com 0
    df_final = df_final.reindex(columns=colunas_modelo, fill_value=0)

    previsao = modelo.predict(df_final)[0]
    probabilidades = modelo.predict_proba(df_final)[0]

    return {
        "previsao": previsao,
        "probabilidades": dict(zip(modelo.classes_, probabilidades.round(4).tolist()))
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")