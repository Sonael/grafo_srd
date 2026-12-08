"""
Junta os CSVs de execuções separadas (um por grupo de modelos) na tabela da
tarefa 1.

    python src/t1_juntar.py /tmp/t1_ref.csv /tmp/t1_sage.csv /tmp/t1_rgcn.csv

Grava resultados/t1_por_semente.csv e resultados/t1_resumo.csv.
"""
import sys

import pandas as pd

from grafo import RESULTADOS
from t1_rodar import MODELOS, resumir

# O primeiro argumento pode ser o prefixo dos arquivos de saída (t1 ou t1_indutivo).
args = sys.argv[1:]
prefixo = args.pop(0) if args and not args[0].endswith(".csv") else "t1"
df = pd.concat([pd.read_csv(c) for c in args], ignore_index=True)
df = df.drop_duplicates(["modelo", "semente"], keep="last")
ordem = {nome: i for i, nome in enumerate(MODELOS)}
df = df.sort_values(["modelo", "semente"], key=lambda s: s.map(ordem) if s.name == "modelo" else s)
RESULTADOS.mkdir(exist_ok=True)
df.to_csv(RESULTADOS / f"{prefixo}_por_semente.csv", index=False)
r = resumir(df)
r.to_csv(RESULTADOS / f"{prefixo}_resumo.csv", index=False)
print(r.to_string(index=False))
