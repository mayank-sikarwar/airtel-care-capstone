import json
import streamlit as st
from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import ChunkStore, answer_question

st.title("Airtel Care Desk Assistant")


@st.cache_resource
def load_resources():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        cfg = json.load(f)
    store = ChunkStore(strategy=cfg["strategy"])
    return store, cfg


store, cfg = load_resources()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        msg = f"Blocked: {decision}"
        st.warning(msg)
        st.session_state.history.append({"question": question, "outcome": msg})
    else:
        ans, _, _ = answer_question(store, question, k=cfg["k"], threshold=cfg["threshold"])
        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
        else:
            st.success(ans)
        st.session_state.history.append({"question": question, "outcome": ans})

for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
    st.sidebar.divider()
