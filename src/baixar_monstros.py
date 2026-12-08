"""
Baixa as criaturas do SRD 5.1 (documento srd-2014) pela API aberta do Open5e
e grava em dados/brutos/srd_monstros.json.

Só a biblioteca padrão. O arquivo baixado já está no repositório; rode isto
para conferir ou atualizar.

    python src/baixar_monstros.py
"""
import json
import time
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DESTINO = RAIZ / "dados" / "brutos" / "srd_monstros.json"
# Páginas pequenas: com 100 criaturas por página a API passa de um minuto.
URL = "https://api.open5e.com/v2/creatures/?document__key=srd-2014&limit=25"
TENTATIVAS = 4

# Do registro da API fica só o que o grafo e os modelos usam.
CAMPOS = ("key", "name", "type", "size", "challenge_rating", "armor_class", "hit_points",
          "ability_scores", "resistances_and_immunities", "environments", "alignment",
          "experience_points", "actions", "traits")


def _enxugar(c: dict) -> dict:
    r = {k: c.get(k) for k in CAMPOS}
    # Das ações e dos traços ficam o nome e o texto: é de onde sai o tipo de
    # dano que a criatura causa.
    r["actions"] = [{"name": a.get("name"), "desc": a.get("desc"),
                     "attacks": [{"damage_type": (at.get("damage_type") or {}).get("key"),
                                  "extra_damage_type": (at.get("extra_damage_type") or {}).get("key")}
                                 for at in (a.get("attacks") or [])]}
                    for a in (c.get("actions") or [])]
    r["traits"] = [{"name": t.get("name"), "desc": t.get("desc")} for t in (c.get("traits") or [])]
    return r


def baixar() -> list[dict]:
    url, tudo = URL, []
    while url:
        pedido = urllib.request.Request(url, headers={"User-Agent": "grafo-srd (projeto academico)"})
        for tentativa in range(TENTATIVAS):
            try:
                with urllib.request.urlopen(pedido, timeout=90) as resposta:
                    pagina = json.load(resposta)
                break
            except OSError as erro:                # tempo esgotado, conexão caída
                if tentativa == TENTATIVAS - 1:
                    raise
                print(f"  falhou ({erro}); tentando de novo")
                time.sleep(3 * (tentativa + 1))
        tudo += pagina["results"]
        url = pagina.get("next")
        print(f"  {len(tudo)}/{pagina.get('count')}")
        time.sleep(0.5)                       # sem pressa: a API é pública e gratuita
    return tudo


if __name__ == "__main__":
    criaturas = [_enxugar(c) for c in baixar()]
    criaturas.sort(key=lambda c: c["key"])
    DESTINO.write_text(json.dumps({
        "_fonte": "Open5e v2, documento srd-2014 (https://api.open5e.com/v2/creatures/)",
        "_licenca": "System Reference Document 5.1, Wizards of the Coast LLC, CC-BY-4.0",
        "criaturas": criaturas}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(criaturas)} criaturas em {DESTINO.relative_to(RAIZ)}")
