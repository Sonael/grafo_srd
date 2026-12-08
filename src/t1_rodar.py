"""
Tarefa 1: roda todos os modelos nas mesmas divisões e grava a tabela.

    python src/t1_rodar.py                 todos os modelos, 10 sementes
    python src/t1_rodar.py --sementes 3    mais rápido, para conferir
    python src/t1_rodar.py --so sage,r-gcn   só os modelos cujo nome contém um dos textos

Saída: resultados/t1_por_semente.csv (uma linha por modelo e semente) e
resultados/t1_resumo.csv (média e desvio padrão no teste).
"""
from __future__ import annotations

import argparse
import time
import warnings

import pandas as pd

from grafo import RESULTADOS, carregar
from t1_dados import SEMENTES, avaliar, dividir, dividir_indutivo, montar_tarefa
from t1_node2vec import node2vec
from t1_referencias import popularidade, por_tipo_de_criatura, tabular

warnings.filterwarnings("ignore")

MODELOS = {
    "Popularidade": lambda t, d, s: popularidade(t, d),
    "Tipo de criatura": lambda t, d, s: por_tipo_de_criatura(t, d),
    "RL, atributos": lambda t, d, s: tabular(t, d, "rl", False, s),
    "GB, atributos": lambda t, d, s: tabular(t, d, "gb", False, s),
    "RL, atributos + vizinhança": lambda t, d, s: tabular(t, d, "rl", True, s),
    "GB, atributos + vizinhança": lambda t, d, s: tabular(t, d, "gb", True, s),
    "Node2Vec + RL": lambda t, d, s: node2vec(t, d, s),
}

try:                                     # a GNN entra quando o módulo existe
    from t1_gnn import MODELOS_GNN
    MODELOS.update(MODELOS_GNN)
except ImportError:
    pass


def rodar(sementes, so: str = "", protocolo: str = "transdutivo") -> pd.DataFrame:
    tarefa = montar_tarefa(carregar())
    linhas = []
    for nome, modelo in MODELOS.items():
        if so and not any(x.strip().lower() in nome.lower() for x in so.split(",")):
            continue
        inicio = time.time()
        for semente in sementes:
            div = (dividir_indutivo if protocolo == "indutivo" else dividir)(tarefa, semente)
            p = modelo(tarefa, div, semente)
            linhas.append({"modelo": nome, "semente": semente,
                           **{f"val_{k}": v for k, v in avaliar(tarefa.rotulos(div.validacao), p["validacao"]).items()},
                           **{f"teste_{k}": v for k, v in avaliar(tarefa.rotulos(div.teste), p["teste"]).items()}})
        feito = pd.DataFrame([l for l in linhas if l["modelo"] == nome])
        print(f"{nome:30} AP {feito.teste_ap.mean():.3f} ± {feito.teste_ap.std():.3f}   "
              f"AUC {feito.teste_auc.mean():.3f} ± {feito.teste_auc.std():.3f}   "
              f"({time.time() - inicio:.0f}s)", flush=True)
    return pd.DataFrame(linhas)


def resumir(df: pd.DataFrame) -> pd.DataFrame:
    r = df.groupby("modelo", sort=False).agg(
        ap=("teste_ap", "mean"), ap_dp=("teste_ap", "std"),
        auc=("teste_auc", "mean"), auc_dp=("teste_auc", "std"),
        val_ap=("val_ap", "mean"), sementes=("semente", "count")).round(4)
    return r.reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sementes", type=int, default=len(SEMENTES))
    ap.add_argument("--so", default="")
    ap.add_argument("--saida", default="", help="grava as linhas por semente neste CSV")
    ap.add_argument("--semente", type=int, default=None, help="roda só esta semente")
    ap.add_argument("--protocolo", choices=("transdutivo", "indutivo"), default="transdutivo")
    args = ap.parse_args()
    sementes = [args.semente] if args.semente is not None else SEMENTES[:args.sementes]
    df = rodar(sementes, args.so, args.protocolo)
    prefixo = "t1_indutivo" if args.protocolo == "indutivo" else "t1"
    RESULTADOS.mkdir(exist_ok=True)
    if args.saida:
        df.to_csv(args.saida, index=False)
    elif not args.so:
        df.to_csv(RESULTADOS / f"{prefixo}_por_semente.csv", index=False)
        resumir(df).to_csv(RESULTADOS / f"{prefixo}_resumo.csv", index=False)
        print("gravado em resultados/")
