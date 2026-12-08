"""
Tarefa 1, Node2Vec: embeddings de nós por passeios aleatórios, mais um
classificador sobre o par.

Os passeios são feitos no grafo de treino (sem as defesas de validação e de
teste), tratado como não dirigido e sem distinguir as relações. Cada nó vira
um vetor pelo Word2Vec (skip-gram) do gensim, e o par (monstro, tipo de
dano) é descrito pelos dois vetores e pelo produto elemento a elemento
deles, que é o que a regressão logística recebe.

Os passeios são implementados aqui (segunda ordem, com os parâmetros p e q
do Node2Vec) para não depender de uma biblioteca compilada.
"""
from __future__ import annotations

import numpy as np
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from t1_dados import Divisao, Tarefa


def _vizinhanca(arestas) -> dict[str, list[str]]:
    viz: dict[str, set[str]] = {}
    for de, para in arestas[["de", "para"]].itertuples(index=False):
        viz.setdefault(de, set()).add(para)
        viz.setdefault(para, set()).add(de)
    return {k: sorted(v) for k, v in viz.items()}


def passeios(arestas, n_por_no: int, comprimento: int, p: float, q: float,
             rng: np.random.Generator) -> list[list[str]]:
    viz = _vizinhanca(arestas)
    conjuntos = {k: set(v) for k, v in viz.items()}
    nos = sorted(viz)
    saida = []
    for _ in range(n_por_no):
        rng.shuffle(nos)
        for inicio in nos:
            passeio = [inicio]
            while len(passeio) < comprimento:
                atual = passeio[-1]
                candidatos = viz[atual]
                if len(passeio) == 1 or (p == 1.0 and q == 1.0):
                    proximo = candidatos[rng.integers(len(candidatos))]
                else:
                    anterior = passeio[-2]
                    # Volta (1/p), fica à mesma distância (1) ou se afasta (1/q).
                    pesos = np.array([1 / p if c == anterior else (1.0 if c in conjuntos[anterior] else 1 / q)
                                      for c in candidatos])
                    proximo = candidatos[rng.choice(len(candidatos), p=pesos / pesos.sum())]
                passeio.append(proximo)
            saida.append(passeio)
    return saida


def embeddings(arestas, semente: int, dim: int = 64, n_por_no: int = 20, comprimento: int = 20,
               janela: int = 5, p: float = 1.0, q: float = 1.0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(semente)
    modelo = Word2Vec(passeios(arestas, n_por_no, comprimento, p, q, rng), vector_size=dim,
                      window=janela, min_count=1, sg=1, negative=5, epochs=5, seed=semente, workers=1)
    return {no: modelo.wv[no] for no in modelo.wv.index_to_key}


def _x_dos_pares(t: Tarefa, emb: dict[str, np.ndarray], pares: np.ndarray, dim: int) -> np.ndarray:
    zero = np.zeros(dim, dtype=np.float32)
    em = np.stack([emb.get(m, zero) for m in t.monstros])      # o monstro sem aresta nenhuma fica em zero
    et = np.stack([emb.get(k, zero) for k in t.tipos])
    a, b = em[pares[:, 0]], et[pares[:, 1]]
    return np.hstack([a, b, a * b])


def node2vec(t: Tarefa, div: Divisao, semente: int = 0, dim: int = 64, p: float = 1.0,
             q: float = 1.0) -> dict[str, np.ndarray]:
    emb = embeddings(div.arestas, semente, dim=dim, p=p, q=q)
    modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    modelo.fit(_x_dos_pares(t, emb, div.treino, dim), t.rotulos(div.treino))
    return {nome: modelo.predict_proba(_x_dos_pares(t, emb, pares, dim))[:, 1]
            for nome, pares in (("validacao", div.validacao), ("teste", div.teste))}
