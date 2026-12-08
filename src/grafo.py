"""Leitura do grafo montado (dados/processados/), para os experimentos."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
PROCESSADOS = RAIZ / "dados" / "processados"
RESULTADOS = RAIZ / "resultados"


@dataclass
class Grafo:
    nos: pd.DataFrame            # id, tipo, nome
    arestas: pd.DataFrame        # de, relacao, para
    atributos: dict              # id -> {atributo: valor}

    def ids(self, tipo: str) -> list[str]:
        """Os ids dos nós de um tipo, em ordem fixa (alfabética)."""
        return sorted(self.nos.loc[self.nos.tipo == tipo, "id"])

    def vizinhos(self, relacao: str) -> dict[str, set[str]]:
        """de -> {para}, para uma relação."""
        saida: dict[str, set[str]] = {}
        for de, para in self.arestas.loc[self.arestas.relacao == relacao, ["de", "para"]].itertuples(index=False):
            saida.setdefault(de, set()).add(para)
        return saida


def carregar() -> Grafo:
    return Grafo(
        nos=pd.read_csv(PROCESSADOS / "nos.csv"),
        arestas=pd.read_csv(PROCESSADOS / "arestas.csv"),
        atributos=json.loads((PROCESSADOS / "atributos.json").read_text(encoding="utf-8")),
    )
