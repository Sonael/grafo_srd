# Aprendizagem de máquina em grafos sobre o SRD de D&D 5e

Projeto da disciplina de modelagem com grafos (UFRPE). O compêndio de regras
de Dungeons & Dragons 5ª edição (SRD 5.1) é modelado como um grafo
heterogêneo de magias, classes, itens mágicos e monstros, e sobre ele são
comparados modelos com e sem a estrutura do grafo.

O compêndio é o que alimenta o RPG Agent, um jogo de RPG com mestre por IA;
este repositório é independente dele.

## O grafo

| | |
|---|---|
| Nós | 1.040 (911 entidades e 129 conceitos) |
| Arestas | 6.059, em 17 relações |
| Maior componente | 1.035 nós |

Entidades: 325 monstros, 319 magias, 255 itens mágicos e 12 classes.
Conceitos, que são os nós que as entidades compartilham: tipo de dano,
condição, ambiente, tipo de criatura, tamanho, escola, efeito, salvaguarda,
raridade, tipo de item e espaço de vestir.

Magias e monstros se encontram nos conceitos: a magia *causa* um tipo de
dano a que o monstro é *imune*, *resistente* ou *vulnerável*, e *impõe* uma
condição a que ele pode ser imune.

## Tarefa 1: prever as defesas de um monstro

Para cada par (monstro, tipo de dano), prever se o monstro é imune ou
resistente. São 4.225 pares, 454 positivos (10,7%). Os pares são divididos
em treino, validação e teste (70/10/20), e as defesas de validação e teste
saem do grafo antes do treino.

Resultados no teste, média e desvio padrão em 10 divisões:

| Modelo | AP | AUC |
|---|---|---|
| Popularidade | 0,194 ± 0,011 | 0,735 ± 0,017 |
| Tipo de criatura | 0,627 ± 0,062 | 0,919 ± 0,014 |
| RL, atributos | 0,632 ± 0,046 | 0,903 ± 0,018 |
| GB, atributos | 0,784 ± 0,050 | 0,947 ± 0,016 |
| RL, atributos + vizinhança | 0,702 ± 0,044 | 0,936 ± 0,010 |
| GB, atributos + vizinhança | 0,925 ± 0,021 | 0,983 ± 0,007 |
| Node2Vec + RL | 0,732 ± 0,044 | 0,945 ± 0,011 |
| GraphSAGE | 0,804 ± 0,053 | 0,946 ± 0,018 |
| R-GCN | 0,897 ± 0,028 | 0,978 ± 0,008 |

RL é regressão logística e GB é gradient boosting. "Atributos" usa só o que é
do próprio monstro; "+ vizinhança" acrescenta, como colunas, os vizinhos de um
passo no grafo.

### Protocolo indutivo

No protocolo acima um monstro pode ter defesas conhecidas no treino. No
indutivo a divisão é por monstro (70/10/20): todas as defesas dos monstros de
validação e de teste saem do grafo, como no caso de uma criatura nova. O modelo
tabular deixa de receber as outras defesas do monstro, e as redes escondem, a
cada época, todas as defesas de metade dos monstros do treino.

| Modelo | AP | AUC |
|---|---|---|
| Popularidade | 0,204 ± 0,026 | 0,739 ± 0,033 |
| Tipo de criatura | 0,624 ± 0,074 | 0,915 ± 0,009 |
| RL, atributos | 0,614 ± 0,085 | 0,892 ± 0,021 |
| GB, atributos | 0,723 ± 0,081 | 0,935 ± 0,017 |
| RL, atributos + vizinhança | 0,626 ± 0,066 | 0,917 ± 0,014 |
| GB, atributos + vizinhança | 0,879 ± 0,042 | 0,973 ± 0,011 |
| Node2Vec + RL | 0,607 ± 0,090 | 0,917 ± 0,017 |
| GraphSAGE | 0,664 ± 0,085 | 0,924 ± 0,011 |
| R-GCN | 0,770 ± 0,052 | 0,952 ± 0,014 |

O gradient boosting com vizinhança continua na frente, e a distância para a
R-GCN cresce.

## Tarefa 2: recomendar magias para classes

Para cada par (magia, classe conjuradora), prever se a classe conjura a
magia. São 319 magias e as 7 classes que têm magias no SRD: 2.233 pares, 828
positivos (37,1%). Mesmo protocolo e mesmos modelos da tarefa 1, na relação
`conjurada_por`.

| Modelo | AP | AUC |
|---|---|---|
| Popularidade | 0,493 ± 0,032 | 0,654 ± 0,026 |
| RL, atributos | 0,518 ± 0,029 | 0,673 ± 0,018 |
| GB, atributos | 0,559 ± 0,042 | 0,698 ± 0,025 |
| RL, atributos + vizinhança | 0,526 ± 0,023 | 0,667 ± 0,021 |
| GB, atributos + vizinhança | 0,613 ± 0,044 | 0,724 ± 0,037 |
| Node2Vec + RL | 0,582 ± 0,028 | 0,704 ± 0,022 |
| GraphSAGE | 0,621 ± 0,046 | 0,715 ± 0,038 |
| R-GCN | 0,623 ± 0,037 | 0,717 ± 0,026 |

A tarefa é bem mais difícil, e os três melhores (R-GCN, GraphSAGE e gradient
boosting com vizinhança) ficam a menos de um desvio padrão uns dos outros.

## Como reproduzir

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export OMP_NUM_THREADS=1
.venv/bin/python src/montar_grafo.py
.venv/bin/python src/t1_rodar.py
.venv/bin/python src/t1_rodar.py --protocolo indutivo
.venv/bin/python src/t2_rodar.py
```

`t1_rodar.py` grava `resultados/t1_por_semente.csv` e
`resultados/t1_resumo.csv` (com `--protocolo indutivo`, os arquivos
`t1_indutivo_`; e `t2_rodar.py`, os arquivos `t2_`); com as 10 sementes em sequência leva cerca de meia hora numa CPU comum (use --semente N para rodar uma por processo, em paralelo, e src/t1_juntar.py para juntar). O
artigo e o pôster são entregues à parte e não ficam no repositório.

O `OMP_NUM_THREADS=1` evita que as bibliotecas numéricas abram dezenas de
threads para um problema pequeno, o que deixa a execução mais lenta.

Os dados brutos já estão em `dados/brutos/`. Para baixar os monstros de novo:

```bash
.venv/bin/python src/baixar_monstros.py
```

## Estrutura

```
dados/brutos/        o SRD em JSON (magias, classes, itens, monstros)
dados/processados/   nos.csv, arestas.csv e atributos.json (saída de montar_grafo.py)
src/                 o código (grafo, modelos, tarefas 1 e 2)
resultados/          o resumo do grafo e os resultados das duas tarefas
```

## Dados e licença

Este trabalho inclui material do System Reference Document 5.1 ("SRD 5.1")
da Wizards of the Coast LLC, disponível em
https://dnd.wizards.com/resources/systems-reference-document. O SRD 5.1 é
licenciado sob a Creative Commons Attribution 4.0 International
(https://creativecommons.org/licenses/by/4.0/legalcode).

Os dados foram obtidos pela API aberta do [Open5e](https://open5e.com)
(documento `srd-2014`). As magias, as classes e os itens vêm traduzidos e
revisados do compêndio do RPG Agent; os monstros, direto da API.

Uma correção feita na fonte: o campo de tipo de dano dos ataques das
criaturas vem quase todo como "thunder" na API. O tipo de dano que cada
criatura causa é extraído do texto das ações.
