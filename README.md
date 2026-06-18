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
| `Character` | (`name`, `movie`) |
| `Theme` / `Trope` / `Pattern` / `VisualMotif` | `name` |

Relationships: `(Movie)-[:HAS_THEME]->(Theme)`, `(Movie)-[:USES_TROPE]->(Trope)`,
`(Movie)-[:HAS_CHARACTER]->(Character)`, `(Movie)-[:CONTAINS_PATTERN]->(Pattern)`,
`(Movie)-[:HAS_MOTIF]->(VisualMotif)`, `(Character)-[:HAS_ARC]->(Pattern)`.

## Project layout

```
data/raw/                                  # input notes (markdown)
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
| `query_graph.py` | Read helpers (offline-aware) |
| `embeddings.py` | Text embeddings (local or LM Studio) + cosine similarity |
| `generate_candidates.py` | Propose connections (LLM, heuristic, or vector) |
| `review_queue.py` | JSONL-backed candidate queue |
| `apply_feedback.py` | Record approve / reject / correct decisions |
| `promote_matches.py` | Turn approved candidates into graph edges |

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

## Demo walkthrough (offline)

```bash
# 1. Extract from markdown in data/raw/ (strict JSON, validated, staged to pending)
python -m src.extract_movie                 # processes every data/raw/*.md
#   or pass explicit notes:
#   python -m src.extract_movie sample_notes/inception.txt sample_notes/the_matrix.txt

# 2. Review what's pending, then approve into the trusted store
python -m src.approve_extraction            # list pending
python -m src.approve_extraction all        # approve all (or pass a slug)

# 3. Create constraints and load into the graph (dry-run Cypher when Neo4J is off)
python -m src.load_to_neo4j --setup

# 4. Generate candidate connections (shared themes/motifs/patterns)
python -m src.generate_candidates
#   add --vector to also propose embedding-based SIMILAR_TO links:
#   python -m src.generate_candidates --vector

# 5. Inspect the review queue
python -m src.review_queue

# 6. Approve the first candidate (demo helper) and promote it
python -m src.apply_feedback
python -m src.promote_matches

# Or do all of the above in the UI:
streamlit run app/streamlit_app.py
```

## Tests

```bash
pytest
```

The suite runs fully offline (mock LLM, dry-run Neo4J) against a temp working
directory — no API keys or database required. It covers schema validation, JSON
extraction robustness, the extraction trust boundary (valid → `pending`, invalid
→ `errors`, never auto-loaded), the approval gate, Neo4J statement/constraint
generation, the review queue, feedback handling, and candidate generation.

## Roadmap

- **Phase 1 (this repo):** schemas, extraction, graph load, candidate
  generation, review queue, feedback, promotion; Streamlit UI; offline-first.
- **Phase 2 (in progress):** embeddings + vector search for candidate
  generation ✅; next: richer Neo4J modeling (vector index), better prompts,
  and evaluation on the collected feedback data.
- **Phase 3:** FastAPI service, background jobs, batch ingestion.
- **Phase 4:** autonomous suggestions — the system asks targeted questions,
  learns from feedback, and promotes high-confidence patterns with oversight.
