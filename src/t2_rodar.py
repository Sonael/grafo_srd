"""
Tarefa 2: recomendar magias para classes.

Para cada par (magia, classe conjuradora), prever se a classe conjura a
magia. São 319 magias e as 7 classes que têm magias no SRD: 2.233 pares, 828
positivos (37%). É a mesma predição de arestas da tarefa 1, na relação
"conjurada_por", com o mesmo protocolo (70/10/20, as arestas de validação e
de teste fora do grafo) e os mesmos modelos.

Os atributos da magia: nível, concentração, ritual, alcance, área, tipo de
ação, escola e efeito. A vizinhança acrescenta os tipos de dano, a
salvaguarda, a condição e as outras classes conhecidas no treino, com a do
próprio par zerada.

    python src/t2_rodar.py                              todas as sementes
    python src/t2_rodar.py --semente 3 --saida x.csv    uma semente (para paralelizar)
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from grafo import RESULTADOS, Grafo, carregar
from t1_dados import SEMENTES, Divisao, Tarefa, avaliar, dividir
from t1_gnn import treinar
from t1_node2vec import node2vec
from t1_referencias import _multi_hot, popularidade

warnings.filterwarnings("ignore")

NUMERICOS_DA_MAGIA = ("nivel", "concentracao", "ritual", "alcance_m", "tem_area")
ACOES = ("acao", "bonus", "reacao", "longa")


def montar_tarefa(g: Grafo) -> Tarefa:
    magias = g.ids("magia")
    conjurada = g.arestas[g.arestas.relacao == "conjurada_por"]
    classes = sorted(conjurada.para.unique())           # só as classes que conjuram
    im, ic = {m: i for i, m in enumerate(magias)}, {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(magias), len(classes)), dtype=np.int64)
    for de, para in conjurada[["de", "para"]].itertuples(index=False):
        y[im[de], ic[para]] = 1
    return Tarefa(g, magias, classes, y, relacoes=("conjurada_por",), numericos=NUMERICOS_DA_MAGIA)


def atributos_proprios(t: Tarefa) -> np.ndarray:
    a = t.grafo.atributos
    numeros = np.array([[float(a[m].get(c) or 0) for c in NUMERICOS_DA_MAGIA] for m in t.monstros])
    numeros[:, 3] = np.log1p(numeros[:, 3])                 # alcance, de 0 a centenas de metros
    acao = np.array([[float(a[m].get("acao") == x) for x in ACOES] for m in t.monstros])
    return np.hstack([numeros, acao,
                      _multi_hot(t, t.grafo.arestas, "da_escola", "escola"),
                      _multi_hot(t, t.grafo.arestas, "tem_efeito", "efeito")])


def montar_x(t: Tarefa, div: Divisao, pares: np.ndarray, com_vizinhanca: bool) -> np.ndarray:
    m, k = pares[:, 0], pares[:, 1]
    blocos = [atributos_proprios(t)[m], np.eye(len(t.tipos))[k]]
    if com_vizinhanca:
        outras = div.y_treino[m].astype(float)
        outras[np.arange(len(pares)), k] = 0                 # a do próprio par seria o rótulo
        blocos += [
            _multi_hot(t, div.arestas, "causa", "tipo_de_dano")[m],
            _multi_hot(t, div.arestas, "pede_salvaguarda", "salvaguarda")[m],
            _multi_hot(t, div.arestas, "impoe", "condicao")[m],
            outras, outras.sum(axis=1, keepdims=True),
        ]
    return np.hstack(blocos)


def tabular(t: Tarefa, div: Divisao, classificador: str, com_vizinhanca: bool, semente: int):
    if classificador == "rl":
        modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    else:
        modelo = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15,
                                                l2_regularization=1.0, random_state=semente)
    modelo.fit(montar_x(t, div, div.treino, com_vizinhanca), t.rotulos(div.treino))
    return {nome: modelo.predict_proba(montar_x(t, div, pares, com_vizinhanca))[:, 1]
            for nome, pares in (("validacao", div.validacao), ("teste", div.teste))}


MODELOS = {
    "Popularidade": lambda t, d, s: popularidade(t, d),
    "RL, atributos": lambda t, d, s: tabular(t, d, "rl", False, s),
    "GB, atributos": lambda t, d, s: tabular(t, d, "gb", False, s),
    "RL, atributos + vizinhança": lambda t, d, s: tabular(t, d, "rl", True, s),
    "GB, atributos + vizinhança": lambda t, d, s: tabular(t, d, "gb", True, s),
    "Node2Vec + RL": lambda t, d, s: node2vec(t, d, s),
    "GraphSAGE": lambda t, d, s: treinar(t, d, "sage", s),
    "R-GCN": lambda t, d, s: treinar(t, d, "rgcn", s),
}


def rodar(sementes) -> pd.DataFrame:
    tarefa = montar_tarefa(carregar())
    linhas = []
    for nome, modelo in MODELOS.items():
        inicio = time.time()
        for semente in sementes:
            div = dividir(tarefa, semente)
            p = modelo(tarefa, div, semente)
            linhas.append({"modelo": nome, "semente": semente,
                           **{f"val_{k}": v for k, v in avaliar(tarefa.rotulos(div.validacao), p["validacao"]).items()},
                           **{f"teste_{k}": v for k, v in avaliar(tarefa.rotulos(div.teste), p["teste"]).items()}})
        feito = pd.DataFrame([l for l in linhas if l["modelo"] == nome])
        print(f"{nome:30} AP {feito.teste_ap.mean():.3f}   AUC {feito.teste_auc.mean():.3f}   "
              f"({time.time() - inicio:.0f}s)", flush=True)
    return pd.DataFrame(linhas)


def resumir(df: pd.DataFrame) -> pd.DataFrame:
    ordem = {nome: i for i, nome in enumerate(MODELOS)}
    df = df.sort_values("modelo", key=lambda s: s.map(ordem), kind="stable")
    r = df.groupby("modelo", sort=False).agg(
        ap=("teste_ap", "mean"), ap_dp=("teste_ap", "std"),
        auc=("teste_auc", "mean"), auc_dp=("teste_auc", "std"),
        val_ap=("val_ap", "mean"), sementes=("semente", "count")).round(4)
    return r.reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semente", type=int, default=None, help="roda só esta semente")
    ap.add_argument("--saida", default="", help="grava as linhas por semente neste CSV")
    ap.add_argument("--juntar", nargs="*", default=None, help="junta CSVs de execuções separadas")
    args = ap.parse_args()
    RESULTADOS.mkdir(exist_ok=True)
    if args.juntar is not None:
        df = pd.concat([pd.read_csv(c) for c in args.juntar], ignore_index=True)
    else:
        df = rodar([args.semente] if args.semente is not None else SEMENTES)
    if args.saida:
        df.to_csv(args.saida, index=False)
    else:
        df.to_csv(RESULTADOS / "t2_por_semente.csv", index=False)
        r = resumir(df)
        r.to_csv(RESULTADOS / "t2_resumo.csv", index=False)
        print(r.to_string(index=False))
