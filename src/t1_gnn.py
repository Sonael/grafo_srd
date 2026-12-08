"""
Tarefa 1, redes neurais em grafos: R-GCN e GraphSAGE.

O grafo heterogêneo vira um grafo só de índices: todo nó tem um número, toda
relação tem um número, e cada aresta entra nos dois sentidos (a volta é uma
relação própria, "inversa de"). A R-GCN usa o tipo da relação na troca de
mensagens; a GraphSAGE trata todas as arestas igual, e serve para medir o
quanto o tipo da relação importa.

Entrada de cada nó: um vetor do tipo do nó, um vetor próprio do nó (aprendido)
e, nos monstros, os atributos numéricos (ND, CA, PV, os seis atributos).

Treino. Se a aresta a prever está no grafo, o modelo só aprende a copiá-la.
Então, a cada época, uma parte das defesas conhecidas (FRACAO_ESCONDIDA) sai
da troca de mensagens e é exatamente dela que a previsão é cobrada, junto com
os pares negativos do treino. É a mesma situação do teste: prever uma defesa
que não está no grafo, vendo as outras.

A época é escolhida pela AP na validação; não há outra busca de
hiperparâmetros (os valores são os de sempre para grafos deste tamanho).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.nn import RGCNConv, SAGEConv

from t1_dados import Divisao, Tarefa

torch.set_num_threads(1)

DIM = 64
EPOCAS = 300
AVALIAR_A_CADA = 5
FRACAO_ESCONDIDA = 0.5
DROPOUT = 0.3


class Rede(nn.Module):
    def __init__(self, n_nos: int, n_tipos_de_no: int, d_num: int, n_relacoes: int, conv: str):
        super().__init__()
        self.conv_nome = conv
        self.emb_no = nn.Embedding(n_nos, DIM)
        self.emb_tipo = nn.Embedding(n_tipos_de_no, DIM)
        self.proj = nn.Linear(d_num, DIM)
        if conv == "rgcn":
            self.convs = nn.ModuleList([RGCNConv(DIM, DIM, n_relacoes, num_bases=8) for _ in range(2)])
        else:
            self.convs = nn.ModuleList([SAGEConv(DIM, DIM) for _ in range(2)])
        self.decod = nn.Sequential(nn.Linear(3 * DIM, DIM), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(DIM, 1))
        nn.init.normal_(self.emb_no.weight, std=0.1)

    def codificar(self, d: "Dados", edge_index, edge_type):
        h = self.emb_tipo(d.tipo_do_no) + self.emb_no.weight + self.proj(d.x_num) * d.tem_num
        h = nn.functional.dropout(h, DROPOUT, self.training)
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index, edge_type) if self.conv_nome == "rgcn" else conv(h, edge_index)
            if i < len(self.convs) - 1:
                h = nn.functional.dropout(torch.relu(h), DROPOUT, self.training)
        return h

    def pontuar(self, h, monstros, tipos):
        a, b = h[monstros], h[tipos]
        return self.decod(torch.cat([a, b, a * b], dim=1)).squeeze(1)


class Dados:
    """O grafo de uma divisão, em tensores."""

    def __init__(self, t: Tarefa, div: Divisao):
        nos = t.grafo.nos.sort_values("id").reset_index(drop=True)
        self.indice = {k: i for i, k in enumerate(nos.id)}
        tipos_de_no = sorted(nos.tipo.unique())
        self.tipo_do_no = torch.tensor([tipos_de_no.index(x) for x in nos.tipo])
        self.n_nos, self.n_tipos_de_no = len(nos), len(tipos_de_no)

        # Atributos numéricos dos monstros, padronizados; zero nos outros nós.
        a = t.grafo.atributos
        num = np.array([[float(a[m].get(c) or 0) for c in t.numericos] for m in t.monstros])
        for campo in ("nd", "pv", "alcance_m"):          # escalas longas
            if campo in t.numericos:
                j = t.numericos.index(campo)
                num[:, j] = np.log1p(num[:, j])
        num = (num - num.mean(axis=0)) / (num.std(axis=0) + 1e-9)
        self.x_num = torch.zeros(self.n_nos, len(t.numericos))
        self.tem_num = torch.zeros(self.n_nos, 1)
        self.no_do_monstro = torch.tensor([self.indice[m] for m in t.monstros])
        self.no_do_tipo = torch.tensor([self.indice[k] for k in t.tipos])
        self.x_num[self.no_do_monstro] = torch.tensor(num, dtype=torch.float)
        self.tem_num[self.no_do_monstro] = 1.0

        # Arestas nos dois sentidos; a volta é a relação r + n_relacoes.
        relacoes = sorted(t.grafo.arestas.relacao.unique())
        self.n_relacoes = 2 * len(relacoes)
        ar = div.arestas
        de = torch.tensor([self.indice[x] for x in ar.de])
        para = torch.tensor([self.indice[x] for x in ar.para])
        rel = torch.tensor([relacoes.index(x) for x in ar.relacao])
        self.edge_index = torch.cat([torch.stack([de, para]), torch.stack([para, de])], dim=1)
        self.edge_type = torch.cat([rel, rel + len(relacoes)])

        # De qual par (monstro, tipo) do treino cada aresta de defesa é: -1 nas outras.
        im, ik = {m: i for i, m in enumerate(t.monstros)}, {k: i for i, k in enumerate(t.tipos)}
        par = np.full(len(ar), -1)
        defesa = ar.relacao.isin(t.relacoes).to_numpy()
        par[defesa] = [im[m] * len(t.tipos) + ik[k] for m, k in zip(ar.de[defesa], ar.para[defesa])]
        self.par_da_aresta = torch.tensor(np.concatenate([par, par]))

        y = t.rotulos(div.treino)
        self.pos = torch.tensor(div.treino[y == 1])
        self.neg = torch.tensor(div.treino[y == 0])
        self.n_tipos = len(t.tipos)

    def pares_para_nos(self, pares):
        pares = torch.as_tensor(pares)
        return self.no_do_monstro[pares[:, 0]], self.no_do_tipo[pares[:, 1]]


def treinar(t: Tarefa, div: Divisao, conv: str, semente: int = 0) -> dict[str, np.ndarray]:
    torch.manual_seed(semente)
    rng = np.random.default_rng(semente)
    d = Dados(t, div)
    rede = Rede(d.n_nos, d.n_tipos_de_no, d.x_num.shape[1], d.n_relacoes, conv)
    otimizador = torch.optim.Adam(rede.parameters(), lr=0.01, weight_decay=5e-4)
    y_val = t.rotulos(div.validacao)
    melhor = {"ap": -1.0}

    for epoca in range(1, EPOCAS + 1):
        rede.train()
        # Metade das defesas conhecidas sai do grafo e vira o que se cobra.
        if div.indutiva:
            # Indutivo: metade dos MONSTROS do treino perde todas as defesas,
            # e a previsão é cobrada em todos os pares deles, como no teste.
            sorteio = torch.tensor(rng.random(len(t.monstros)) < FRACAO_ESCONDIDA)
            escondidas = d.pos[sorteio[d.pos[:, 0]]]
            negativos = d.neg[sorteio[d.neg[:, 0]]]
        else:
            escondidas = d.pos[torch.tensor(rng.random(len(d.pos)) < FRACAO_ESCONDIDA)]
            negativos = d.neg
        ids = escondidas[:, 0] * d.n_tipos + escondidas[:, 1]
        fica = ~torch.isin(d.par_da_aresta, ids)
        h = rede.codificar(d, d.edge_index[:, fica], d.edge_type[fica])
        pares = torch.cat([escondidas, negativos])
        alvo = torch.cat([torch.ones(len(escondidas)), torch.zeros(len(negativos))])
        peso = torch.tensor(len(negativos) / max(len(escondidas), 1))
        perda = nn.functional.binary_cross_entropy_with_logits(
            rede.pontuar(h, *d.pares_para_nos(pares)), alvo, pos_weight=peso)
        otimizador.zero_grad()
        perda.backward()
        otimizador.step()

        if epoca % AVALIAR_A_CADA == 0:
            rede.eval()
            with torch.no_grad():
                h = rede.codificar(d, d.edge_index, d.edge_type)
                p_val = torch.sigmoid(rede.pontuar(h, *d.pares_para_nos(div.validacao))).numpy()
                ap = average_precision_score(y_val, p_val)
                if ap > melhor["ap"]:
                    p_teste = torch.sigmoid(rede.pontuar(h, *d.pares_para_nos(div.teste))).numpy()
                    melhor = {"ap": ap, "epoca": epoca, "validacao": p_val, "teste": p_teste}
    return {"validacao": melhor["validacao"], "teste": melhor["teste"]}


MODELOS_GNN = {
    "GraphSAGE": lambda t, d, s: treinar(t, d, "sage", s),
    "R-GCN": lambda t, d, s: treinar(t, d, "rgcn", s),
}
