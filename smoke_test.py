from dotenv import load_dotenv
load_dotenv()  # load .env BEFORE importing Langfuse, so it finds the keys

from langchain_ollama import ChatOllama
from langfuse import get_client
from langfuse.langchain import CallbackHandler

# Local model via Ollama; temperature=0 → consistent answers; reasoning=False → no "thinking" step
llm = ChatOllama(model="qwen3.6:35b-a3b", temperature=0, reasoning=False)

# The callback handler records every LLM call as a trace in Langfuse
langfuse_handler = CallbackHandler()

response = llm.invoke(
    "In one sentence: what is a flaky test in CI?",
    config={"callbacks": [langfuse_handler]},
)

print("Answer:", response.content)
print("Tokens:", response.usage_metadata)

# Langfuse sends traces in the background in batches.
# A short script can exit before they're sent, so flush them explicitly.
get_client().flush()
