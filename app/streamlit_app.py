"""Streamlit UI for the AI Movie Wiki prototype.

Run with:  streamlit run app/streamlit_app.py

The app drives the same ``src`` functions used on the command line:
Ingest -> Review -> Promote, plus a Graph stats view. It works fully offline
(mock LLM + dry-run Neo4J) and lights up the real services when configured.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make the project importable when launched via `streamlit run app/...`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import approve_extraction, review_queue  # noqa: E402
from src.apply_feedback import apply_feedback  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.extract_movie import stage_extraction  # noqa: E402
from src.generate_candidates import generate_candidates  # noqa: E402
from src.llm_client import get_llm_client  # noqa: E402
from src.load_to_neo4j import Neo4jClient  # noqa: E402
from src.promote_matches import promote_matches  # noqa: E402
from src.query_graph import GraphQuery  # noqa: E402
from src.question_generator import feedback_from_answers, generate_questions  # noqa: E402
from src.schemas import FeedbackDecision, MovieProfile  # noqa: E402
from src.seed_graph import seed_graph  # noqa: E402

# The seven reviewer decisions surfaced in the review UI.
_DECISIONS = [
    FeedbackDecision.APPROVE, FeedbackDecision.REJECT, FeedbackDecision.PARTLY_ACCURATE,
    FeedbackDecision.TOO_BROAD, FeedbackDecision.TOO_SPECIFIC, FeedbackDecision.WRONG_LABEL,
    FeedbackDecision.BETTER_EXPLANATION,
]

st.set_page_config(page_title="AI Movie Wiki", page_icon="🎬", layout="wide")
settings = get_settings()


def _sidebar() -> None:
    st.sidebar.title("🎬 AI Movie Wiki")
    provider = get_llm_client(settings).name
    st.sidebar.markdown("**Capabilities**")
    st.sidebar.write(f"LLM: `{provider}`" + ("" if settings.has_llm() else " (offline mock)"))
    st.sidebar.write("Neo4J: " + (f"`{settings.neo4j_uri}`" if settings.has_neo4j() else "`dry-run`"))
    st.sidebar.caption("Phase 1 prototype — local-first. Configure `.env` to enable live services.")


def tab_ingest() -> None:
    st.header("Ingest a movie note")
    st.caption("Extract a structured profile. Extractions are staged to "
               "`pending/` and are **not** loaded into the graph until approved.")

    sample = ""
    sample_dir = settings.data_dir.parent / "sample_notes"
    choices = sorted(p.name for p in sample_dir.glob("*.txt")) if sample_dir.exists() else []
    picked = st.selectbox("Load a sample note (optional)", ["—"] + choices)
    if picked != "—":
        sample = (sample_dir / picked).read_text(encoding="utf-8")

    note = st.text_area("Movie note", value=sample, height=240, key="note_input")
    if st.button("Extract", type="primary") and note.strip():
        with st.spinner("Extracting…"):
            result = stage_extraction(note, source="streamlit", settings=settings)
        if result.ok:
            st.success(f"Validated and staged '{result.profile.title}' to pending review.")
        else:
            st.error("Validation failed — not staged. See pending/errors.")
            st.code(result.error)

    st.divider()
    st.subheader("Pending review")
    pending = approve_extraction.list_pending(settings)
    if not pending:
        st.info("No pending extractions.")
        return
    for path in pending:
        profile = MovieProfile.model_validate_json(path.read_text(encoding="utf-8"))
        with st.container(border=True):
            st.markdown(f"**{profile.title}** — {len(profile.characters)} characters, "
                        f"{len(profile.themes)} themes, {len(profile.patterns)} patterns")
            with st.expander("JSON"):
                st.json(profile.model_dump(mode="json"))
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve", key=f"ap-{path.stem}"):
                approve_extraction.approve(str(path), settings)
                st.rerun()
            if c2.button("✅ Approve & load to graph", key=f"al-{path.stem}"):
                dest = approve_extraction.approve(str(path), settings)
                with Neo4jClient(settings) as client:
                    if not client.dry_run:
                        client.create_constraints()
                    client.load_profile(MovieProfile.model_validate_json(dest.read_text()))
                st.success("Approved and loaded (or dry-run printed to console).")
                st.rerun()


def tab_review() -> None:
    st.header("Review candidate connections")
    col_gen, col_vec = st.columns([1, 2])
    include_vector = col_vec.checkbox(
        "Include vector similarity (SIMILAR_TO)", value=True,
        help="Also propose links from embedding similarity, not just shared labels.")
    if col_gen.button("Generate candidates"):
        with st.spinner("Generating…"):
            generate_candidates(settings, include_vector=include_vector)
        st.rerun()

    pending = review_queue.list_pending(settings)
    if not pending:
        st.info("No pending candidates. Seed or extract ≥2 movies, then generate candidates.")
        return

    for cand in pending:
        with st.container(border=True):
            # Source / target / predicted relationship / explanation / confidence / evidence
            st.markdown(
                f"**{cand.source_ref.name}** ({cand.source_ref.label}) — "
                f"`{cand.relationship}` → **{cand.target_ref.name}** ({cand.target_ref.label})  ·  "
                f"confidence {cand.confidence:.2f}"
            )
            st.caption(f"Explanation: {cand.rationale}")
            if cand.evidence:
                st.caption("Evidence: " + ", ".join(cand.evidence))

            with st.form(key=f"form-{cand.id}"):
                answers: dict[str, str] = {}
                for q in generate_questions(cand, settings):
                    if q.kind == "text":
                        answers[q.id] = st.text_input(q.text, key=f"{cand.id}-{q.id}")
                    else:
                        answers[q.id] = st.radio(q.text, q.options, key=f"{cand.id}-{q.id}",
                                                 horizontal=True) if q.options else ""
                decision = st.selectbox("Decision", _DECISIONS,
                                        format_func=lambda d: d.value.replace("_", " "),
                                        key=f"dec-{cand.id}")
                if st.form_submit_button("Submit feedback"):
                    feedback = feedback_from_answers(cand, decision, answers, reviewer="streamlit")
                    apply_feedback(feedback, settings)
                    st.success(f"Recorded '{decision.value}' for {cand.source_ref.name} → "
                               f"{cand.target_ref.name}.")
                    st.rerun()


def tab_promote() -> None:
    st.header("Promote approved matches")
    st.caption("Write reviewer-approved connections into the graph.")
    if st.button("Promote now", type="primary"):
        count = promote_matches(settings)
        st.success(f"Promoted {count} match(es). " +
                   ("(Neo4J dry-run — see console.)" if not settings.has_neo4j() else ""))


def tab_graph() -> None:
    st.header("Graph overview")
    if st.button("Seed graph (5 movies + patterns)"):
        with st.spinner("Seeding…"):
            counts = seed_graph(settings)
        st.success(f"Seeded {counts['movies']} movies, {counts['patterns']} patterns, "
                   f"{counts['relations']} pattern relations.")
        st.rerun()
    with GraphQuery(settings) as q:
        st.caption("Source: " + ("extracted files (offline)" if q.offline else settings.neo4j_uri))
        st.write(q.graph_stats())
        movies = q.list_movies()
        st.subheader(f"Movies ({len(movies)})")
        if movies:
            st.table(movies)


def tab_connections() -> None:
    st.header("What connects two characters?")
    st.caption("Find the shared narrative pattern linking two characters.")
    col_a, col_b = st.columns(2)
    name_a = col_a.text_input("Character A", value="Neo")
    name_b = col_b.text_input("Character B", value="Truman Burbank")
    if st.button("Find connection", type="primary") and name_a and name_b:
        with GraphQuery(settings) as q:
            result = q.what_connects(name_a, name_b)
        st.markdown(f"**{result['explanation']}**")
        if result["shared_patterns"]:
            st.write(result["shared_patterns"])


def main() -> None:
    _sidebar()
    ingest, review, promote, graph, connections = st.tabs(
        ["Ingest", "Review", "Promote", "Graph", "Connections"])
    with ingest:
        tab_ingest()
    with review:
        tab_review()
    with promote:
        tab_promote()
    with graph:
        tab_graph()
    with connections:
        tab_connections()


main()
