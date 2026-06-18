# 🎬 AI Movie Wiki / Movie Graph

A local-first prototype for understanding movies with an LLM + Neo4J. The system
extracts structured knowledge (characters, themes, tropes, motifs, scenes,
narrative patterns) from free-form notes, proposes candidate connections between
movies, lets a human review them, stores the feedback, and promotes approved
predictions into the graph.

This repository is **Phase 1**: a working, well-structured skeleton. It runs
end-to-end with **no external services** thanks to graceful fallbacks — a mock
LLM and a dry-run Neo4J writer — and lights up real services when you configure
them.

## Pipeline

```
  data/raw/*.md
       │  extract_movie     (LLM → strict JSON → Pydantic validation)
       ├── valid ──► data/pending/extracted/*.json   (untrusted, awaits review)
       └── invalid ► data/pending/errors/*.json       (error + raw response)
       │
       │  approve_extraction   (human gate)
       ▼
  data/extracted/*.json ──► load_to_neo4j ──► Neo4J graph
       │                       (constraints + nodes + relationships)
       │  generate_candidates  (LLM / shared-element heuristic / vector similarity)
       ▼
  review_queue.jsonl  ──►  human review (Streamlit / CLI)
       │  apply_feedback
       ├──► data/approved/   (approved → promote_matches → Neo4J edges)
       └──► data/feedback/   (rejected/corrected → learning data)
```

**Trust boundary:** extraction never writes to the trusted store or to Neo4J.
It validates with Pydantic and stages to `data/pending/extracted/`; invalid
responses are saved (with the raw LLM output) to `data/pending/errors/` and go
no further. A human approves pending extractions into `data/extracted/` before
anything reaches the graph.

### Graph model

| Node | Uniqueness constraint |
| --- | --- |
| `Movie` | `title` |
| `Character` | (`name`, `movie`) and `id` |
| `Theme` / `Trope` / `Pattern` / `VisualMotif` | `name` |
| `Feedback` | `id` (append-only review records) |

Structural relationships: `(Movie)-[:HAS_THEME]->(Theme)`, `(Movie)-[:USES_TROPE]->(Trope)`,
`(Movie)-[:HAS_CHARACTER]->(Character)`, `(Movie)-[:CONTAINS_PATTERN]->(Pattern)`,
`(Movie)-[:HAS_MOTIF]->(VisualMotif)`, `(Character)-[:HAS_ARC]->(Pattern)`.

Pattern↔Pattern relationships: `(Pattern)-[:BROADER_THAN]->(Pattern)`,
`-[:VARIATION_OF]->`, `-[:INVERTS]->`, `-[:SUBVERTS]->`.

Reviewer-approved (promoted) relationships carry provenance, e.g.
`(Character)-[:PARALLEL_ARC {confidence, source:"ai+user", explanation, created_at}]->(Character)`.
Labels and relationship types are validated as plain identifiers before any
interpolation — the LLM never executes Cypher.

## Project layout

```
data/raw/                                  # input notes (markdown)
data/seed/                                 # authored v1.0 corpus (5 movies + patterns)
data/pending/{extracted,errors}/           # staged extractions + validation failures
data/{extracted,approved,feedback}/        # trusted / approved / learning data
prompts/                                   # LLM prompt templates
src/                                       # pipeline modules (see below)
app/streamlit_app.py                       # review UI
logs/                                      # ingestion & feedback JSONL logs
sample_notes/                              # demo input notes
```

### `src/` modules

| Module | Responsibility |
| --- | --- |
| `config.py` | Settings + capability detection (`has_llm`, `has_neo4j`) |
| `schemas.py` | Pydantic models for every entity and prediction |
| `llm_client.py` | Provider abstraction: Anthropic, LM Studio, mock |
| `extract_movie.py` | Note → strict JSON → validate → stage to `pending/` |
| `approve_extraction.py` | Human gate: promote `pending/extracted` → `data/extracted` |
| `validate_profile.py` | Validate an extracted JSON file |
| `load_to_neo4j.py` | Constraints, node upserts, relationships (or dry-run Cypher) |
| `query_graph.py` | Read helpers incl. `what_connects(a, b)` (offline-aware) |
| `embeddings.py` | Text embeddings (local or LM Studio) + cosine similarity |
| `generate_candidates.py` | Propose connections (LLM, heuristic, vector, character arcs) |
| `question_generator.py` | Classification questions for a candidate (LLM-assisted, templated fallback) |
| `review_queue.py` | JSONL-backed candidate queue |
| `apply_feedback.py` | Record the 7 feedback decisions (append-only, also to Neo4J) |
| `promote_matches.py` | Promote approved candidates into provenance-tagged edges |
| `seed_graph.py` | Load the authored v1.0 corpus (movies + patterns) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # optional — defaults run fully offline
```

### Optional live services

- **Anthropic:** set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`.
- **LM Studio (local):** start its server, then set `LLM_PROVIDER=lmstudio`
  (defaults point at `http://localhost:1234/v1`).
- **Neo4J:** run a database (e.g. `docker run -p7687:7687 -p7474:7474 -e NEO4J_AUTH=neo4j/password neo4j:5`)
  and set `NEO4J_URI=bolt://localhost:7687`, `NEO4J_USER`, `NEO4J_PASSWORD`.

When a service isn't configured, the matching step falls back automatically
(mock extraction / heuristic candidates / printed Cypher).

## Walkthrough (offline)

```bash
# 1. Seed the authored corpus: 5 movies + patterns + pattern relations.
#    Loads into the trusted store (and Neo4J / dry-run Cypher).
python -m src.seed_graph

# 2. Generate candidate connections. Always includes cross-movie character
#    parallels (shared arc patterns) — e.g. Neo <-> Truman Burbank.
python -m src.generate_candidates            # add --vector for SIMILAR_TO too

# 3. Inspect the review queue
python -m src.review_queue

# 4. Review + approve, then promote into the graph
python -m src.apply_feedback                 # demo: approve the first candidate
python -m src.promote_matches                # writes [:PARALLEL_ARC {source:"ai+user", ...}]

# 5. Query connections
python -c "from src.query_graph import GraphQuery; \
print(GraphQuery().what_connects('Neo','Truman Burbank')['explanation'])"

# The full LLM path also works: drop notes in data/raw/, then
#   python -m src.extract_movie            # strict JSON -> validate -> pending
#   python -m src.approve_extraction all   # human gate -> trusted store
#   python -m src.load_to_neo4j --setup    # constraints + load

# Or do all of the above in the UI (Seed, Review, Promote, Connections tabs):
streamlit run app/streamlit_app.py
```

Expected answer for step 5:

> Neo and Truman Burbank both follow the pattern 'identity awakening through
> painful truth'. A character discovers their world is constructed, rejects the
> false reality, and gains selfhood through painful truth.

## Tests

```bash
pytest
```

The suite runs fully offline (mock LLM, dry-run Neo4J) against a temp working
directory — no API keys or database required. It covers schema validation, JSON
extraction robustness, the extraction trust boundary (valid → `pending`, invalid
→ `errors`, never auto-loaded), the approval gate, Neo4J statement/constraint
generation (incl. pattern relations, feedback nodes, and Cypher-injection
guards), candidate generation (incl. character arc parallels), the question
generator, the append-only feedback loop, promotion provenance, the seed corpus,
and the `what_connects` query.

## Roadmap

- **v1.0 (this repo):** schemas, gated extraction, graph load, candidate
  generation (heuristic + vector + character arcs), classification-question
  generator, append-only feedback loop (7 decisions, stored in Neo4J),
  promotion into provenance-tagged relationships, Pattern↔Pattern relations,
  authored 5-movie seed corpus, and the `what_connects` query. Offline-first,
  fully tested.
- **Next:** richer Neo4J modeling (vector index), evaluation of candidate
  strategies against the collected feedback, a FastAPI service and batch
  ingestion, and—carefully—more automation of the suggestion loop with human
  oversight retained.
