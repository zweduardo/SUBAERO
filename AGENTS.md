# TCCMBAIABigData_Public

Regras globais: `~/projects/AGENTS.md`.

## O que é
Projeto final (TCC) do MBA em IA e Big Data (ICMC-USP), o **SUBAERO**: uma rede neural de grafos heterogênea (GNN) que prevê o atraso de chegada, em minutos, de voos comerciais brasileiros.
Voos, aeroportos, aeronaves e clima são modelados como um grafo no Neo4j. Resultado principal: MAE de 6,7 min na validação, com holdout excluindo cinco aeroportos do treino.

## Stack
- Python 3.11 (Anaconda)
- torch, torch_geometric, wandb
- neo4j (driver Python), pandas, numpy, scikit-learn, requests
- Neo4j local em `bolt://localhost:7687`; credenciais em variáveis de ambiente

## Estrutura
- `load_data.py`: ingestão de voos, aeroportos e clima no Neo4j
- `enrich_aircraft_age.py`, `create_next_rotation.py`: enriquecimento de features e arestas
- `build_graph.py`: extrai do Neo4j e gera o `graph.pt` (PyG HeteroData)
- `train.py`, `train_holdout.py`: treino e validação holdout
- `predict.py`: inferência de atrasos
- `api_calls.py`, `build_train_iterative_rotation.py`: scripts auxiliares
- `docs/`: `ARCHITECTURE.md`, `EXPERIMENTO_GNN.md`, `PIPELINE.md`, `PIPELINE_DIARIO.md`, `superpowers/plans`, `superpowers/specs`
- `paper_text.txt`, `requirements.txt`

## Como rodar e testar
```bash
python build_graph.py --sample 2000 --output data/graph_poc.pt --stats
python train.py --model gat --graph data/graph_poc.pt --output models/model_gat.pt --epochs 80
python predict.py --graph data/graph_poc.pt --model models/model_gat.pt --model-type gat
```
Para o dataset completo: `python build_graph.py --filter-airports --output data/graph_major.pt --stats` e depois o treino equivalente. Não há suíte de testes no repositório.

## Cuidados
- Credenciais do Neo4j e das APIs externas (OpenSky, OpenWeatherMap) em variáveis de ambiente; nunca commitar chaves.
- O Neo4j precisa estar no ar antes de `load_data.py` e `build_graph.py`.
- O dataset nacional (~1,17M voos) consome muita memória: use `--sample` no PoC e subgraph partitioning no HGT.
- Evite commitar `.DS_Store`; detalhes de arquitetura e pipeline ficam em `docs/`.

## Fluxo Git
Nunca commitar na branch principal: branch nova, `pre-commit` sem `--no-verify`, pull request. O merge é feito pelo dono do repositório.

## Skills relevantes
Ligados em `.claude/skills` e `.agents/skills` (origem: `~/projects/_skills`).
- `new-project`
- `code-review-and-quality`
- `modern-python`
- `python-testing-patterns`
- `pandas-pro`
