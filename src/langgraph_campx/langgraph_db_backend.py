from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing import List
from langgraph.checkpoint.sqlite import SqliteSaver
import os 
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import sqlite3

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

model = ChatGroq(model="openai/gpt-oss-20b", groq_api_key=groq_api_key)
model.invoke("hey")

class State(TypedDict):
    messages:Annotated[List[BaseMessage], add_messages]


def chat_node(state):
    return {"messages": [model.invoke(state["messages"])]}

graph = StateGraph(State)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)
conn = sqlite3.connect("langgraph.db", check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)
wf = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads() -> List[str]:
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)
