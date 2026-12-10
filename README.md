# CI Pipeline First Responder

An AI agent that triages failed CI builds: it classifies the failure, finds similar
past incidents, suggests a fix, and creates a ticket only after human approval.
Runs fully locally (Ollama), traced with Langfuse.

## Usage

    uv run cli.py build.log                       # interactive
    cat build.log | uv run cli.py - --json        # CI / pipes (never prompts)
    cat build.log | uv run cli.py - --yes --json  # CI with auto-approved ticket

## Architecture

    classify ──flaky_test──► suggest_rerun ► END        (no LLM call: rule is enough)
       └─other─► retrieve ► suggest_fix ► human_approval ─yes─► create_ticket ► END
                                                         └─no──► END

- **LangGraph** state machine; checkpointer enables pause/resume for approval
- **Structured output** (Pydantic schema enforced by Ollama constrained decoding)
- **RAG**: past incidents embedded with qwen3-embedding, cosine similarity
- **Safety**: logs treated as untrusted input; no side effect without approval;
  non-interactive runs default to *no*
- **Model**: qwen3.6:35b-a3b (MoE, ~3B active params) via Ollama, local, no data leaves the machine

## Evaluation

12 labelled build logs (code / flaky_test / infra / dependency).

| Version | Accuracy | Avg root_cause words | ≤25 words | Latency (warm) |
|---|---|---|---|---|
| v1 | 12/12 | 34.9 | 3/12 | ~0.8s |
| v2 (explicit one-sentence rule + example) | 12/12 | 10.4 | 12/12 | ~0.6s |

Run it: `uv run classify.py`

## Known limitations / next steps

- Retrieved incidents sometimes leak irrelevant details into fixes → add a
  similarity threshold and a faithfulness metric
- Eval set is too easy (100%) → add ambiguous logs and prompt-injection cases
- Self-reported confidence is not calibrated
- In-memory checkpointer and vector store → Postgres checkpointer + pgvector for production
- Run the eval in CI on every prompt/model change
