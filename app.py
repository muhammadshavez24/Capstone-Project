"""Part E4 Care Console: offline Streamlit assistant with guard rails and grounded RAG."""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_chunks


@st.cache_resource
def load_rag_store():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        cfg = json.load(f)
    chunks, vecs = build_chunks(cfg["strategy"])
    return cfg, chunks, vecs


st.title("Airtel Care & Retention Assistant")

if "history" not in st.session_state:
    st.session_state.history = []

cfg, chunks, vecs = load_rag_store()

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        msg = f"Blocked: {decision}"
        st.warning(msg)
        st.session_state.history.append({"question": question, "outcome": msg})
    else:
        ans = answer_question(
            question,
            cfg["strategy"],
            cfg["k"],
            cfg["threshold"],
            chunks=chunks,
            vecs=vecs,
        )
        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
        else:
            st.success(ans)
        st.session_state.history.append({"question": question, "outcome": ans})

st.sidebar.header("Conversation History")
for entry in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {entry['question']}\n\n**A:** {entry['outcome']}")
    st.sidebar.divider()
