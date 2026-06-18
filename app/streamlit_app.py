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

from src import review_queue  # noqa: E402
from src.apply_feedback import apply_feedback  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.extract_movie import extract_movie, save_profile  # noqa: E402
from src.generate_candidates import generate_candidates  # noqa: E402
from src.llm_client import get_llm_client  # noqa: E402
from src.load_to_neo4j import Neo4jLoader  # noqa: E402
from src.promote_matches import promote_matches  # noqa: E402
from src.query_graph import GraphQuery  # noqa: E402
from src.schemas import FeedbackDecision, UserFeedback  # noqa: E402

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
    st.caption("Paste notes about a movie; the LLM extracts a structured profile.")

    sample = ""
    sample_dir = settings.data_dir.parent / "sample_notes"
    choices = sorted(p.name for p in sample_dir.glob("*.txt")) if sample_dir.exists() else []
    picked = st.selectbox("Load a sample note (optional)", ["—"] + choices)
    if picked != "—":
        sample = (sample_dir / picked).read_text(encoding="utf-8")

    note = st.text_area("Movie note", value=sample, height=240, key="note_input")
    if st.button("Extract", type="primary") and note.strip():
        with st.spinner("Extracting…"):
            profile = extract_movie(note, source_name="streamlit")
            save_profile(profile, settings)
        st.session_state["last_profile"] = profile.model_dump(mode="json")
        st.success(f"Extracted '{profile.title}'.")

    if "last_profile" in st.session_state:
        profile = st.session_state["last_profile"]
        st.subheader(f"Profile: {profile['title']}")
        cols = st.columns(3)
        cols[0].metric("Characters", len(profile["characters"]))
        cols[1].metric("Themes", len(profile["themes"]))
        cols[2].metric("Scenes", len(profile["scenes"]))
        with st.expander("Full JSON"):
            st.json(profile)
        if st.button("Load into graph"):
            from src.schemas import MovieProfile

            with Neo4jLoader(settings) as loader:
                loader.load_profile(MovieProfile.model_validate(profile))
            st.success("Loaded (or dry-run printed to console).")


def tab_review() -> None:
    st.header("Review candidate connections")
    if st.button("Generate candidates"):
        with st.spinner("Generating…"):
            generate_candidates(settings)
        st.rerun()

    pending = review_queue.list_pending(settings)
    if not pending:
        st.info("No pending candidates. Extract ≥2 movies, then generate candidates.")
        return

    for cand in pending:
        with st.container(border=True):
            st.markdown(
                f"**{cand.source_ref.name}** — `{cand.relationship}` → "
                f"**{cand.target_ref.name}**  ·  confidence {cand.confidence:.2f}"
            )
            st.caption(cand.rationale)
            c1, c2, c3 = st.columns(3)
            if c1.button("✅ Approve", key=f"a-{cand.id}"):
                apply_feedback(UserFeedback(candidate_id=cand.id, decision=FeedbackDecision.APPROVE,
                                            reviewer="streamlit"), settings)
                st.rerun()
            if c2.button("❌ Reject", key=f"r-{cand.id}"):
                apply_feedback(UserFeedback(candidate_id=cand.id, decision=FeedbackDecision.REJECT,
                                            reviewer="streamlit"), settings)
                st.rerun()
            new_rel = c3.text_input("Corrected relationship", key=f"c-{cand.id}", placeholder=cand.relationship)
            if c3.button("✏️ Correct", key=f"cb-{cand.id}") and new_rel:
                apply_feedback(UserFeedback(candidate_id=cand.id, decision=FeedbackDecision.CORRECT,
                                            corrected_relationship=new_rel, reviewer="streamlit"), settings)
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
    with GraphQuery(settings) as q:
        st.caption("Source: " + ("extracted files (offline)" if q.offline else settings.neo4j_uri))
        st.write(q.graph_stats())
        movies = q.list_movies()
        st.subheader(f"Movies ({len(movies)})")
        if movies:
            st.table(movies)


def main() -> None:
    _sidebar()
    ingest, review, promote, graph = st.tabs(["Ingest", "Review", "Promote", "Graph"])
    with ingest:
        tab_ingest()
    with review:
        tab_review()
    with promote:
        tab_promote()
    with graph:
        tab_graph()


main()
