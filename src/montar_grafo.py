"""
Monta o grafo heterogêneo do SRD 5.1 a partir de dados/brutos/.

Entidades: magia, classe, item mágico, monstro.
Conceitos (nós que as entidades compartilham): escola, tipo de dano,
salvaguarda, condição, efeito, raridade, tipo de item, espaço de vestir,
tipo de criatura, tamanho, ambiente.

Saída, em dados/processados/:
  nos.csv        id, tipo, nome
  arestas.csv    de, relacao, para
  atributos.json os atributos numéricos e o texto de cada entidade
E em resultados/grafo_resumo.json, as contagens que o relatório cita.

    python src/montar_grafo.py
"""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
BRUTOS = RAIZ / "dados" / "brutos"
PROCESSADOS = RAIZ / "dados" / "processados"
RESULTADOS = RAIZ / "resultados"

# Os treze tipos de dano do 5e. A chave em inglês é a das duas fontes.
TIPOS_DE_DANO = {
    "acid": "ácido", "bludgeoning": "concussão", "cold": "frio", "fire": "fogo", "force": "força",
    "lightning": "elétrico", "necrotic": "necrótico", "piercing": "perfurante", "poison": "veneno",
    "psychic": "psíquico", "radiant": "radiante", "slashing": "cortante", "thunder": "trovão",
}
# As condições vêm em português nas magias e em inglês nos monstros.
CONDICOES_EN = {
    "poisoned": "envenenado", "charmed": "enfeitiçado", "frightened": "amedrontado",
    "paralyzed": "paralisado", "exhaustion": "exaustão", "petrified": "petrificado",
    "prone": "caído", "restrained": "contido", "grappled": "agarrado", "blinded": "cego",
    "deafened": "surdo", "stunned": "atordoado", "unconscious": "inconsciente",
    "invisible": "invisível", "incapacitated": "incapacitado",
}
# O campo damage_type dos ataques da API vem quase todo "thunder" (532 de
# 542): está errado na fonte. O tipo de dano que a criatura causa sai do
# texto das ações ("17 (2d10 + 6) piercing damage").
_DANO_NO_TEXTO = re.compile(r"\b(" + "|".join(TIPOS_DE_DANO) + r")\s+damage", re.IGNORECASE)


def norm(texto) -> str:
    t = unicodedata.normalize("NFKD", str(texto or "")).encode("ascii", "ignore").decode()
    return " ".join(t.lower().split())


def _lista(d) -> list:
    return d if isinstance(d, list) else list(d.values())


def _ler(nome: str, chave: str) -> list[dict]:
    return _lista(json.loads((BRUTOS / nome).read_text(encoding="utf-8"))[chave])


class Grafo:
    def __init__(self) -> None:
        self.nos: dict[str, dict] = {}
        self.arestas: list[tuple[str, str, str]] = []
        self.atributos: dict[str, dict] = {}

    def no(self, tipo: str, nome: str, rotulo: str = "") -> str:
        chave = f"{tipo}:{norm(nome)}"
        self.nos.setdefault(chave, {"id": chave, "tipo": tipo, "nome": rotulo or nome})
        return chave

    def aresta(self, de: str, relacao: str, para: str) -> None:
        tripla = (de, relacao, para)
        if tripla not in self._vistas:
            self._vistas.add(tripla)
            self.arestas.append(tripla)

    _vistas: set = set()


def montar() -> Grafo:
    g = Grafo()
    g._vistas = set()
    magias = _ler("srd_magias.json", "magias")
    classes = _ler("srd_classes.json", "classes")
    itens = json.loads((BRUTOS / "srd_itens.json").read_text(encoding="utf-8"))
    magicos = _lista(itens["magicos"])
    monstros = _ler("srd_monstros.json", "criaturas")

    def dano(chave: str) -> str:
        return g.no("tipo_de_dano", chave, TIPOS_DE_DANO[chave])

    # ---- classes e magias --------------------------------------------------
    for c in classes:
        k = g.no("classe", c["nome"])
        g.atributos[k] = {"dado_de_vida": c.get("dado_de_vida"), "conjurador": bool(c.get("conjurador"))}
    magia_por_nome = {}
    for m in magias:
        k = g.no("magia", m["nome"])
        magia_por_nome[norm(m.get("nome_srd"))] = magia_por_nome[norm(m["nome"])] = k
        g.atributos[k] = {
            "nivel": int(m["nivel"]), "concentracao": bool(m.get("concentracao")),
            "ritual": bool(m.get("ritual")), "alcance_m": m.get("alcance_m"),
            "tem_area": bool(m.get("area")), "acao": m.get("acao"),
            "texto": m.get("descricao_en") or m.get("resumo") or "",
        }
        for c in m.get("classes") or []:
            g.aresta(k, "conjurada_por", g.no("classe", c))
        g.aresta(k, "da_escola", g.no("escola", m["escola"]))
        if m.get("efeito"):
            g.aresta(k, "tem_efeito", g.no("efeito", m["efeito"]))
        for tipo in [m.get("tipo_dano")] + [e.get("tipo") for e in m.get("dano_extra") or []
                                           if isinstance(e, dict)]:
            if tipo in TIPOS_DE_DANO:
                g.aresta(k, "causa", dano(tipo))
        if m.get("salvaguarda"):
            g.aresta(k, "pede_salvaguarda", g.no("salvaguarda", m["salvaguarda"]))
        if m.get("condicao"):
            g.aresta(k, "impoe", g.no("condicao", m["condicao"]))

    # ---- itens mágicos -----------------------------------------------------
    for i in magicos:
        k = g.no("item_magico", i["nome"])
        g.atributos[k] = {"sintonizacao": bool(i.get("sintonizacao")), "texto": i.get("texto_srd") or ""}
        g.aresta(k, "do_tipo", g.no("tipo_de_item", i["tipo"]))
        g.aresta(k, "da_raridade", g.no("raridade", i["raridade"]))
        if i.get("slot"):
            g.aresta(k, "veste_em", g.no("espaco", i["slot"]))
        efeito = i.get("efeito") if isinstance(i.get("efeito"), dict) else {}
        uso = efeito.get("uso") or i.get("uso") or {}
        for e in uso.get("magias") or []:
            alvo = magia_por_nome.get(norm(e.get("magia")))
            if alvo:
                g.aresta(k, "conjura", alvo)

    # ---- monstros ----------------------------------------------------------
    for c in monstros:
        k = g.no("monstro", c["name"])
        atributos = c.get("ability_scores") or {}
        acoes = c.get("actions") or []
        g.atributos[k] = {
            "nd": float(c["challenge_rating"]), "ca": c.get("armor_class"), "pv": c.get("hit_points"),
            **{a: atributos.get(a) for a in ("strength", "dexterity", "constitution",
                                            "intelligence", "wisdom", "charisma")},
            "n_acoes": len(acoes), "n_tracos": len(c.get("traits") or []),
            "texto": " ".join((a.get("desc") or "") for a in acoes + (c.get("traits") or [])),
        }
        g.aresta(k, "do_tipo_de_criatura", g.no("tipo_de_criatura", c["type"]["key"], c["type"]["name"]))
        g.aresta(k, "do_tamanho", g.no("tamanho", c["size"]["key"], c["size"]["name"]))
        for amb in c.get("environments") or []:
            g.aresta(k, "vive_em", g.no("ambiente", amb["key"], amb["name"]))
        r = c.get("resistances_and_immunities") or {}
        for campo, relacao in (("damage_immunities", "imune_a"), ("damage_resistances", "resiste_a"),
                               ("damage_vulnerabilities", "vulneravel_a")):
            for d in r.get(campo) or []:
                if d["key"] in TIPOS_DE_DANO:
                    g.aresta(k, relacao, dano(d["key"]))
        for cond in r.get("condition_immunities") or []:
            g.aresta(k, "imune_a_condicao", g.no("condicao", CONDICOES_EN.get(cond["key"], cond["key"])))
        for acao in acoes:
            for tipo in _DANO_NO_TEXTO.findall(acao.get("desc") or ""):
                g.aresta(k, "causa", dano(tipo.lower()))
    return g


ENTIDADES = ("magia", "classe", "item_magico", "monstro")


def resumo(g: Grafo) -> dict:
    tipo = {k: v["tipo"] for k, v in g.nos.items()}
    viz = defaultdict(set)
    for de, _rel, para in g.arestas:
        viz[de].add(para)
        viz[para].add(de)
    # Componentes conexas.
    visto, tamanhos = set(), []
    for k in g.nos:
        if k in visto:
            continue
        pilha, comp = [k], set()
        while pilha:
            x = pilha.pop()
            if x not in comp:
                comp.add(x)
                pilha.extend(viz[x] - comp)
        visto |= comp
        tamanhos.append(len(comp))
    tamanhos.sort(reverse=True)
    entre_entidades = sum(1 for de, _r, para in g.arestas if tipo[de] in ENTIDADES and tipo[para] in ENTIDADES)
    graus = sorted(len(viz[k]) for k in g.nos if tipo[k] in ENTIDADES)
    # Caminhos de dois passos entre entidades de tipos diferentes por um
    # conceito comum: é a estrutura que um modelo de grafo pode usar.
    por_conceito = defaultdict(lambda: defaultdict(set))
    for de, _r, para in g.arestas:
        if tipo[de] in ENTIDADES and tipo[para] not in ENTIDADES:
            por_conceito[para][tipo[de]].add(de)
    pontes = Counter()
    for conceito, grupos in por_conceito.items():
        tipos = sorted(grupos)
        for i, a in enumerate(tipos):
            for b in tipos[i + 1:]:
                pontes[f"{a}–{tipo[conceito]}–{b}"] += len(grupos[a]) * len(grupos[b])
    return {
        "nos": len(g.nos),
        "nos_por_tipo": dict(Counter(tipo.values()).most_common()),
        "entidades": sum(1 for t in tipo.values() if t in ENTIDADES),
        "arestas": len(g.arestas),
        "arestas_por_relacao": dict(Counter(r for _d, r, _p in g.arestas).most_common()),
        "arestas_entre_entidades": entre_entidades,
        "isolados": sum(1 for k in g.nos if not viz[k]),
        "componentes": len(tamanhos),
        "maior_componente": tamanhos[0],
        "grau_das_entidades": {"minimo": graus[0], "mediana": graus[len(graus) // 2], "maximo": graus[-1],
                               "medio": round(sum(graus) / len(graus), 2)},
        "pares_ligados_por_um_conceito": dict(pontes.most_common()),
    }


def gravar(g: Grafo) -> dict:
    PROCESSADOS.mkdir(parents=True, exist_ok=True)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    with open(PROCESSADOS / "nos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "tipo", "nome"])
        w.writeheader()
        w.writerows(g.nos.values())
    with open(PROCESSADOS / "arestas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["de", "relacao", "para"])
        w.writerows(g.arestas)
    (PROCESSADOS / "atributos.json").write_text(
        json.dumps(g.atributos, ensure_ascii=False, indent=0), encoding="utf-8")
    r = resumo(g)
    (RESULTADOS / "grafo_resumo.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    return r


if __name__ == "__main__":
    r = gravar(montar())
    print(f"{r['nos']} nós ({r['entidades']} entidades), {r['arestas']} arestas, "
          f"{r['arestas_entre_entidades']} entre entidades")
    for nome in ("nos_por_tipo", "arestas_por_relacao", "pares_ligados_por_um_conceito"):
        print(f"\n{nome}:")
        for k, v in r[nome].items():
            print(f"  {k:42} {v:>8,}".replace(",", "."))
    print(f"\ncomponentes: {r['componentes']} (a maior com {r['maior_componente']} nós); "
          f"isolados: {r['isolados']}; grau das entidades: {r['grau_das_entidades']}")
