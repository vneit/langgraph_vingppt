import uuid
import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph_db_backend import wf, retrieve_all_threads


#################################  UTILITY  #################################
def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def message_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def load_chat(thread_id: str) -> None:
    st.session_state["thread_id"] = thread_id
    snapshot = wf.get_state({"configurable": {"thread_id": thread_id}})
    history = []
    for message in snapshot.values.get("messages", []):
        if message.type == "human":
            role = "user"
        elif message.type == "ai":
            role = "assistant"
        else:
            continue
        text = message_text(message)
        if text:
            history.append({"role": role, "content": text})
    st.session_state["message_history"] = history


def reset_chat() -> None:
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


#################################  SESSION  #################################
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = []

add_thread(st.session_state["thread_id"])
st.session_state["chat_threads"] = retrieve_all_threads()

#################################  SIDEBAR  #################################
st.sidebar.title("vinGPT")
if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My conversations")
for tid in st.session_state["chat_threads"]:
    is_active = tid == st.session_state["thread_id"]
    if st.sidebar.button(str(tid), key=f"thread-{tid}", type="primary" if is_active else "secondary"):
        load_chat(tid)
        st.rerun()


#################################  TEXT  #################################
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here")
if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    config = {"configurable": {"thread_id": st.session_state["thread_id"]}}

    def ai_stream():
        for message_chunk, _metadata in wf.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
            stream_mode="messages",
        ):
            if getattr(message_chunk, "content", None) and message_chunk.type in ("ai", "AIMessageChunk"):
                yield message_chunk.content

    with st.chat_message("assistant"):
        ai_message = st.write_stream(ai_stream())

    st.session_state["message_history"].append({"role": "assistant", "content": ai_message})