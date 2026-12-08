"""
Tarefa 1: prever as defesas de um monstro.

Para cada par (monstro, tipo de dano), o rótulo é 1 se o monstro é IMUNE ou
RESISTENTE àquele tipo. São 325 x 13 = 4.225 pares, 454 positivos (10,7%).
A vulnerabilidade fica de fora do rótulo: são só 16 pares.

Protocolo (predição de arestas, transdutivo): os 4.225 pares são divididos
ao acaso em treino (70%), validação (10%) e teste (20%), estratificados pelo
rótulo. As arestas de defesa dos pares de validação e de teste são retiradas
do grafo antes de qualquer modelo vê-lo; as de treino ficam. Um monstro pode
ter uma defesa conhecida (treino) e outra a prever (teste), que é a situação
de completar uma ficha.

Métricas: AP (average precision, a principal, porque as classes são
desbalanceadas) e AUC-ROC, nos pares de teste. Tudo é repetido em várias
sementes e relatado como média e desvio padrão.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from grafo import Grafo

RELACOES_DE_DEFESA = ("imune_a", "resiste_a")
SEMENTES = tuple(range(10))
# Atributos numéricos de um monstro (as linhas da tarefa 1).
NUMERICOS = ("nd", "ca", "pv", "strength", "dexterity", "constitution", "intelligence", "wisdom",
             "charisma", "n_acoes", "n_tracos")


@dataclass
class Tarefa:
    grafo: Grafo
    monstros: list[str]          # ids, em ordem fixa
    tipos: list[str]             # ids dos tipos de dano, em ordem fixa
    y: np.ndarray                # [n_monstros, n_tipos], 0/1
    # A tarefa 2 reusa esta estrutura com magias nas linhas e classes nas
    # colunas; os nomes dos campos ficaram os da tarefa 1.
    relacoes: tuple = RELACOES_DE_DEFESA     # as relações que formam o rótulo
    numericos: tuple = NUMERICOS             # atributos numéricos das linhas

    @property
    def pares(self) -> np.ndarray:
        """Todos os pares (índice do monstro, índice do tipo), [n_pares, 2]."""
        m, t = np.meshgrid(np.arange(len(self.monstros)), np.arange(len(self.tipos)), indexing="ij")
        return np.stack([m.ravel(), t.ravel()], axis=1)

    def rotulos(self, pares: np.ndarray) -> np.ndarray:
        return self.y[pares[:, 0], pares[:, 1]]


@dataclass
class Divisao:
    treino: np.ndarray           # pares [n, 2]
    validacao: np.ndarray
    teste: np.ndarray
    arestas: pd.DataFrame        # o grafo SEM as defesas de validação e teste
    y_treino: np.ndarray         # [n_monstros, n_tipos]: as defesas que o modelo pode ver
    indutiva: bool = False       # os monstros de validação e teste não têm defesa nenhuma no grafo


def montar_tarefa(g: Grafo) -> Tarefa:
    monstros, tipos = g.ids("monstro"), g.ids("tipo_de_dano")
    im, it = {m: i for i, m in enumerate(monstros)}, {t: i for i, t in enumerate(tipos)}
    y = np.zeros((len(monstros), len(tipos)), dtype=np.int64)
    defesas = g.arestas[g.arestas.relacao.isin(RELACOES_DE_DEFESA)]
    for de, para in defesas[["de", "para"]].itertuples(index=False):
        y[im[de], it[para]] = 1
    return Tarefa(g, monstros, tipos, y)


def dividir(t: Tarefa, semente: int) -> Divisao:
    pares = t.pares
    y = t.rotulos(pares)
    treino, resto, y_tr, y_resto = train_test_split(pares, y, test_size=0.30, stratify=y,
                                                    random_state=semente)
    validacao, teste = train_test_split(resto, test_size=2 / 3, stratify=y_resto, random_state=semente)
    return _divisao(t, treino, validacao, teste, indutiva=False)


def dividir_indutivo(t: Tarefa, semente: int) -> Divisao:
    """
    Protocolo indutivo: a divisão é por MONSTRO (70/10/20, estratificada por
    ter ou não alguma defesa). Todos os pares de um monstro de validação ou de
    teste ficam escondidos: o modelo não conhece nenhuma defesa dele, só o
    resto da ficha. É a situação de criar uma criatura nova.
    """
    tem_defesa = (t.y.sum(axis=1) > 0).astype(int)
    monstros = np.arange(len(t.monstros))
    m_treino, m_resto = train_test_split(monstros, test_size=0.30, stratify=tem_defesa, random_state=semente)
    m_val, m_teste = train_test_split(m_resto, test_size=2 / 3, stratify=tem_defesa[m_resto],
                                      random_state=semente)
    pares = t.pares
    dos = lambda ms: pares[np.isin(pares[:, 0], ms)]
    return _divisao(t, dos(m_treino), dos(m_val), dos(m_teste), indutiva=True)


def _divisao(t: Tarefa, treino, validacao, teste, indutiva: bool) -> Divisao:
    # As defesas escondidas saem do grafo, nas duas relações.
    escondidos = {(t.monstros[m], t.tipos[k]) for m, k in np.concatenate([validacao, teste])}
    a = t.grafo.arestas
    e_defesa = a.relacao.isin(t.relacoes)
    escondida = e_defesa & pd.Series(list(zip(a.de, a.para)), index=a.index).isin(escondidos)
    y_treino = np.zeros_like(t.y)
    y_treino[treino[:, 0], treino[:, 1]] = t.y[treino[:, 0], treino[:, 1]]
    return Divisao(treino, validacao, teste, a[~escondida].reset_index(drop=True), y_treino, indutiva)


def avaliar(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"ap": float(average_precision_score(y, p)), "auc": float(roc_auc_score(y, p))}
