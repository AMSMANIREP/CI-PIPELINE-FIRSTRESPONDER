import json
import sys
from typing import TypedDict

from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

from classify import MODEL, classify  # reuse the evaluated classifier

llm = ChatOllama(model=MODEL, temperature=0, reasoning=False)

# ---------- Retrieval: embed past incidents into an in-memory vector store ----------
with open("data/past_incidents.jsonl") as f:
    incidents = [json.loads(line) for line in f if line.strip()]
store = InMemoryVectorStore(OllamaEmbeddings(model="qwen3-embedding:0.6b"))
store.add_documents([Document(page_content=i["symptom"], metadata=i) for i in incidents])


# ---------- State: the data shared by all nodes ----------
class State(TypedDict, total=False):
    build_id: str
    log: str
    triage: dict
    similar: list[dict]
    fix: str
    approved: bool
    ticket: str


# ---------- Nodes: each takes the state, returns only the fields it updates ----------
def classify_node(state: State):
    return {"triage": classify(state["log"]).model_dump()}  # Pydantic object → plain dict

def suggest_rerun(state: State):
    # Deterministic: no LLM call needed for flaky tests (saves cost and time)
    return {"fix": "Flaky test: rerun the build and add the test to the quarantine list."}


def retrieve(state: State):
    t = state["triage"]
    docs = store.similarity_search(f"{t["category"]}: {t["root_cause"]}", k=2)
    return {"similar": [d.metadata for d in docs]}


def suggest_fix(state: State):
    t = state["triage"]
    past = "\n".join(f"- {s['symptom']} -> fix: {s['fix']}" for s in state["similar"])
    prompt = (
        f"A CI build failed.\nCategory: {t["category"]}\nRoot cause: {t["root_cause"]}\n"
        f"Similar past incidents and how they were fixed:\n{past}\n\n"
        "Suggest a concrete fix in at most 3 short bullet points."
    )
    return {"fix": llm.invoke(prompt).content}


def human_approval(state: State):
    # Pauses the graph; the checkpointer saves state until a human resumes it
    answer = interrupt({
        "build_id": state["build_id"],
        "category": state["triage"]["category"],
        "root_cause": state["triage"]["root_cause"],
        "proposed_fix": state["fix"],
        "question": "Create a Jira ticket? (y/n)",
    })
    return {"approved": answer == "y"}


def create_ticket(state: State):
    # Mock tool. A real version would call the Jira API with a least-privilege token.
    return {"ticket": f"CI-{state['build_id'].upper()}: {state['triage']["root_cause"]}"}


# ---------- Routing functions for conditional edges ----------
def after_classify(state: State) -> str:
    return "flaky" if state["triage"]["category"] == "flaky_test" else "real"


def after_approval(state: State) -> str:
    return "yes" if state["approved"] else "no"


def build_graph():
    g = StateGraph(State)
    g.add_node("classify", classify_node)
    g.add_node("suggest_rerun", suggest_rerun)
    g.add_node("retrieve", retrieve)
    g.add_node("suggest_fix", suggest_fix)
    g.add_node("human_approval", human_approval)
    g.add_node("create_ticket", create_ticket)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", after_classify,
                            {"flaky": "suggest_rerun", "real": "retrieve"})
    g.add_edge("suggest_rerun", END)
    g.add_edge("retrieve", "suggest_fix")
    g.add_edge("suggest_fix", "human_approval")
    g.add_conditional_edges("human_approval", after_approval,
                            {"yes": "create_ticket", "no": END})
    g.add_edge("create_ticket", END)
    return g.compile(checkpointer=InMemorySaver())


def main():
    build_id = sys.argv[1] if len(sys.argv) > 1 else "b01"
    with open("data/logs.jsonl") as f:
        logs = {item["id"]: item for item in map(json.loads, f)}

    graph = build_graph()
    config = {
        "configurable": {"thread_id": build_id},       # checkpointer key: one thread per build
        "callbacks": [CallbackHandler()],              # Langfuse tracing
        "run_name": f"triage-{build_id}",              # readable trace name
        "metadata": {"langfuse_session_id": build_id}, # groups both runs (before/after pause)
    }

    result = graph.invoke({"build_id": build_id, "log": logs[build_id]["log"]}, config)

    if "__interrupt__" in result:  # graph paused at human_approval
        print(json.dumps(result["__interrupt__"][0].value, indent=2))
        answer = input("Approve? (y/n): ").strip().lower()
        result = graph.invoke(Command(resume=answer), config)  # resume from the checkpoint

    print("\ncategory:", result["triage"]["category"])
    print("fix:", result.get("fix"))
    print("ticket:", result.get("ticket", "-"))
    get_client().flush()


if __name__ == "__main__":
    main()
