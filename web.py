from __future__ import annotations

import re
import uuid

import streamlit as st
from langgraph.types import Command

from talent_market_scout.graph import build_graph

@st.cache_resource
def get_graph():
    # MemorySaver persists checkpoints for this process; each browser session
    # gets an independent thread_id and resumes that same thread.
    return build_graph()


def _field_for_question(question: str) -> str:
    match = re.search(r"\(([a-z_]+):", question)
    return match.group(1) if match else "answer"


def _invoke_and_store(value):
    state = st.session_state
    result = get_graph().invoke(
        value,
        config={"configurable": {"thread_id": state.thread_id}},
    )
    state.result = result
    interrupts = result.get("__interrupt__", [])
    state.pending_questions = interrupts[0].value.get("questions", []) if interrupts else []
    state.pending = bool(interrupts)


def main():
    st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")
    st.title("Talent Market Scout")
    st.caption("Explore job postings and hiring-market signals using Adzuna.")

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.pending = False
        st.session_state.pending_questions = []
        st.session_state.result = None

    if st.button("Start a new request"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.pending = False
        st.session_state.pending_questions = []
        st.session_state.result = None

    if not st.session_state.pending and st.session_state.result is None:
        with st.form("request_form"):
            request_text = st.text_area(
                "Hiring request",
                placeholder="Find entry-level software engineer jobs in Bangalore, India, posted in the last 180 days.",
                height=100,
            )
            submitted = st.form_submit_button("Search market", type="primary")
        if submitted:
            if not request_text.strip():
                st.error("Enter a hiring request to continue.")
            else:
                with st.spinner("Planning and searching job postings…"):
                    _invoke_and_store({"raw_request": request_text.strip()})
                st.rerun()

    if st.session_state.pending:
        st.subheader("Please clarify")
        st.write("Answer the questions below. Enter **Any** when you have no preference.")
        with st.form("clarification_form"):
            answers = {}
            required_empty = []
            for index, question in enumerate(st.session_state.pending_questions):
                field = _field_for_question(question)
                st.markdown(f"**{question}**")
                if field == "work_mode":
                    value = st.selectbox(
                        "Work mode", ["Any", "Remote", "Hybrid", "On-site"],
                        key=f"answer_{index}_{field}", label_visibility="collapsed",
                    )
                    answers[field] = None if value == "Any" else value.lower()
                else:
                    value = st.text_input(
                        field.replace("_", " ").title(),
                        key=f"answer_{index}_{field}",
                        label_visibility="collapsed",
                        placeholder="Any" if field in {"seniority", "desired_skills", "currency"} else "Type your answer",
                    )
                    if field in {"role", "location"} and not value.strip():
                        required_empty.append(field)
                    if field == "desired_skills":
                        answers[field] = value
                    elif value.strip():
                        answers[field] = None if value.strip().casefold() == "any" else value.strip()
            submitted = st.form_submit_button("Continue search", type="primary")
        if submitted:
            if required_empty:
                st.error("Please answer the required field(s): " + ", ".join(required_empty))
            else:
                with st.spinner("Resuming the same search and analyzing postings…"):
                    _invoke_and_store(Command(resume=answers))
                st.rerun()

    result = st.session_state.result
    if result and not st.session_state.pending:
        st.markdown(result.get("brief_markdown", "The run finished without a rendered brief."))
        with st.expander("View JSON brief"):
            st.code(result.get("brief_json", "{}"), language="json")
        with st.expander("View run state"):
            st.json({
                "questions_asked": result.get("questions_asked", []),
                "clarification_answers": result.get("clarification_answers", {}),
                "search_plan": result.get("search_plan").model_dump()
                if result.get("search_plan") else None,
                "search_notes": result.get("search_notes", []),
            })


if __name__ == "__main__":
    main()