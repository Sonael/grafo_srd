"""
Tarefa 1, modelos de referência: duas heurísticas e os modelos tabulares.

Heurísticas
  popularidade       a frequência do tipo de dano entre as defesas do treino
  tipo de criatura   a frequência do tipo de dano entre os monstros do mesmo
                     tipo de criatura (mortos-vivos, dragões...), no treino

Tabulares, em dois conjuntos de atributos
  A "atributos"      só o que é do próprio monstro: ND, CA, PV, os seis
                     atributos, tamanho, tipo de criatura
  B "+ vizinhança"   A mais os vizinhos de um passo no grafo, achatados em
                     colunas: ambientes, tipos de dano que causa, condições a
                     que é imune, vulnerabilidades e as outras defesas
                     conhecidas no treino

O conjunto B é a referência justa para um modelo de grafo: ele vê a mesma
vizinhança de um passo, só que como tabela.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from t1_dados import NUMERICOS, Divisao, Tarefa


# ---------------------------------------------------------------------------
# Atributos
# ---------------------------------------------------------------------------

def _multi_hot(t: Tarefa, arestas, relacao: str, tipo_do_alvo: str) -> np.ndarray:
    """[n_monstros, n_alvos]: 1 onde o monstro tem a relação com o alvo."""
    alvos = t.grafo.ids(tipo_do_alvo)
    ia, im = {a: i for i, a in enumerate(alvos)}, {m: i for i, m in enumerate(t.monstros)}
    x = np.zeros((len(t.monstros), len(alvos)))
    sub = arestas[(arestas.relacao == relacao) & arestas.de.isin(im)]
    for de, para in sub[["de", "para"]].itertuples(index=False):
        if para in ia:
            x[im[de], ia[para]] = 1
    return x


def atributos_proprios(t: Tarefa) -> np.ndarray:
    """Conjunto A: o que é do monstro, sem olhar para os vizinhos."""
    a = t.grafo.atributos
    numeros = np.array([[float(a[m].get(c) or 0) for c in NUMERICOS] for m in t.monstros])
    numeros[:, 0] = np.log1p(numeros[:, 0])            # ND vai de 0 a 30
    numeros[:, 2] = np.log1p(numeros[:, 2])            # PV, de 1 a 676
    return np.hstack([numeros,
                      _multi_hot(t, t.grafo.arestas, "do_tamanho", "tamanho"),
                      _multi_hot(t, t.grafo.arestas, "do_tipo_de_criatura", "tipo_de_criatura")])


def montar_x(t: Tarefa, div: Divisao, pares: np.ndarray, com_vizinhanca: bool) -> np.ndarray:
    m, k = pares[:, 0], pares[:, 1]
    tipo = np.eye(len(t.tipos))[k]
    blocos = [atributos_proprios(t)[m], tipo]
    if com_vizinhanca:
        causa = _multi_hot(t, div.arestas, "causa", "tipo_de_dano")
        vulneravel = _multi_hot(t, div.arestas, "vulneravel_a", "tipo_de_dano")
        # As outras defesas conhecidas no treino. A do próprio par é zerada:
        # nos pares de treino ela seria o rótulo.
        outras = div.y_treino[m].astype(float)
        outras[np.arange(len(pares)), k] = 0
        if div.indutiva:
            # O monstro novo não tem defesa conhecida: a coluna ficaria cheia
            # no treino e vazia no teste, e o modelo aprenderia a depender dela.
            outras[:] = 0
        blocos += [
            _multi_hot(t, div.arestas, "vive_em", "ambiente")[m],
            causa[m], vulneravel[m],
            _multi_hot(t, div.arestas, "imune_a_condicao", "condicao")[m],
            outras, outras.sum(axis=1, keepdims=True),
            # Do par: o monstro causa este tipo de dano? É vulnerável a ele?
            causa[m, k][:, None], vulneravel[m, k][:, None],
        ]
    return np.hstack(blocos)


# ---------------------------------------------------------------------------
# Heurísticas
# ---------------------------------------------------------------------------

def popularidade(t: Tarefa, div: Divisao) -> dict[str, np.ndarray]:
    y = t.rotulos(div.treino)
    soma, conta = np.zeros(len(t.tipos)), np.zeros(len(t.tipos))
    np.add.at(soma, div.treino[:, 1], y)
    np.add.at(conta, div.treino[:, 1], 1)
    p = soma / np.maximum(conta, 1)
    return {"validacao": p[div.validacao[:, 1]], "teste": p[div.teste[:, 1]]}


def por_tipo_de_criatura(t: Tarefa, div: Divisao, suavizacao: float = 2.0) -> dict[str, np.ndarray]:
    """P(defesa | tipo de criatura, tipo de dano), puxada para a popularidade quando há poucos casos."""
    criatura = _multi_hot(t, t.grafo.arestas, "do_tipo_de_criatura", "tipo_de_criatura").argmax(axis=1)
    n_c, n_t = criatura.max() + 1, len(t.tipos)
    y = t.rotulos(div.treino)
    soma, conta = np.zeros((n_c, n_t)), np.zeros((n_c, n_t))
    np.add.at(soma, (criatura[div.treino[:, 0]], div.treino[:, 1]), y)
    np.add.at(conta, (criatura[div.treino[:, 0]], div.treino[:, 1]), 1)
    geral = soma.sum(axis=0) / np.maximum(conta.sum(axis=0), 1)
    p = (soma + suavizacao * geral) / (conta + suavizacao)

    def prever(pares):
        return p[criatura[pares[:, 0]], pares[:, 1]]
    return {"validacao": prever(div.validacao), "teste": prever(div.teste)}


# ---------------------------------------------------------------------------
# Tabulares
# ---------------------------------------------------------------------------

def _classificador(nome: str, semente: int):
    if nome == "rl":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=semente)


def tabular(t: Tarefa, div: Divisao, classificador: str, com_vizinhanca: bool,
            semente: int = 0) -> dict[str, np.ndarray]:
    modelo = _classificador(classificador, semente)
    modelo.fit(montar_x(t, div, div.treino, com_vizinhanca), t.rotulos(div.treino))
    return {nome: modelo.predict_proba(montar_x(t, div, pares, com_vizinhanca))[:, 1]
            for nome, pares in (("validacao", div.validacao), ("teste", div.teste))}
