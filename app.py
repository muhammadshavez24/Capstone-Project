"""Part E4: Airtel Care Desk Streamlit console (offline, guarded, grounded RAG)."""
import json

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import ChunkStore, answer_question


@st.cache_resource
def load_rag_resources():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    kb_df = pd.read_csv("data/kb_articles.csv", dtype=str, keep_default_na=False)
    store = ChunkStore(kb_df, choice["strategy"])
    return store, choice


def main():
    st.title("Airtel Care Desk Assistant")

    if "history" not in st.session_state:
        st.session_state["history"] = []

    store, choice = load_rag_resources()

    question = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            msg = f"Blocked: {decision}"
            st.warning(msg)
            st.session_state["history"].append({"question": question, "outcome": msg})
        else:
            ans = answer_question(store, question, k=choice["k"], threshold=choice["threshold"])
            if ans in (FALLBACK, REFUSAL):
                st.error(ans)
            else:
                st.success(ans)
            st.session_state["history"].append({"question": question, "outcome": ans})

    st.sidebar.markdown("### Conversation History")
    for item in st.session_state["history"]:
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
