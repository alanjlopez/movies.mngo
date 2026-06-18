"""Promote approved candidate matches into real Neo4J relationships.

Reads the approved candidates in ``data/approved`` and writes the corresponding
edge into the graph (or prints dry-run Cypher when Neo4J is not configured).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .load_to_neo4j import Neo4jLoader, _safe_ident
from .schemas import CandidateMatch


def _approved_candidates(settings: Settings) -> list[CandidateMatch]:
    out: list[CandidateMatch] = []
    for path in sorted(settings.approved_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            out.append(CandidateMatch.model_validate(payload["candidate"]))
        except Exception:  # noqa: BLE001
            continue
    return out


def build_promotion(candidate: CandidateMatch) -> tuple[str, dict[str, Any]]:
    """Cypher to MERGE the reviewer-approved relationship between two nodes.

    Labels and the relationship type come from the candidate, so they are
    validated as plain identifiers before being interpolated. The resulting
    edge carries provenance: ``source="ai+user"`` (proposed by AI, approved by
    a human), the explanation, confidence, and a creation timestamp.
    """
    src, tgt = candidate.source_ref, candidate.target_ref
    a_label = _safe_ident(src.label)
    b_label = _safe_ident(tgt.label)
    rel = _safe_ident(candidate.relationship)
    cypher = (
        f"MERGE (a:{a_label} {{id: $aid}}) "
        f"MERGE (b:{b_label} {{id: $bid}}) "
        f"MERGE (a)-[r:{rel}]->(b) "
        f"SET r.confidence = $confidence, r.source = 'ai+user', "
        f"r.explanation = $explanation, r.created_at = $created_at"
    )
    params = {
        "aid": src.id, "bid": tgt.id,
        "confidence": candidate.confidence,
        "explanation": candidate.rationale,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    return cypher, params


def promote_matches(settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    candidates = _approved_candidates(settings)
    if not candidates:
        print("No approved candidates to promote.")
        return 0

    statements = [build_promotion(c) for c in candidates]
    with Neo4jLoader(settings) as loader:
        loader.run(statements)

    where = "dry-run output" if not settings.has_neo4j() else settings.neo4j_uri
    print(f"Promoted {len(candidates)} approved match(es) ({where}).")
    return len(candidates)


if __name__ == "__main__":
    raise SystemExit(0 if promote_matches() >= 0 else 1)
