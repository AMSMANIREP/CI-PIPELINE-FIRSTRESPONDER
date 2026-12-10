import argparse
import json
import sys
import uuid

from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.types import Command

from agent import build_graph


def parse_args():
    p = argparse.ArgumentParser(prog="triage", description="Triage a failed CI build log.")
    p.add_argument("logfile", help="Path to the build log, or '-' to read from stdin")
    p.add_argument("--yes", action="store_true", help="Auto-approve ticket creation (for CI use)")
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # 1. Read input: a file, or stdin so it works in pipes: `cat build.log | triage -`
    try:
        log = sys.stdin.read() if args.logfile == "-" else open(args.logfile).read()
    except FileNotFoundError:
        print(f"error: file not found: {args.logfile}", file=sys.stderr)
        return 2
    if not log.strip():
        print("error: log is empty", file=sys.stderr)
        return 2

    run_id = uuid.uuid4().hex[:8]  # unique ID per run: thread_id + Langfuse session
    graph = build_graph()
    config = {
        "configurable": {"thread_id": run_id},
        "callbacks": [CallbackHandler()],
        "run_name": f"triage-cli-{run_id}",
        "metadata": {"langfuse_session_id": run_id, "langfuse_tags": ["cli"]},
    }

    # 2. Run until done or until the human-approval pause
    result = graph.invoke({"build_id": run_id, "log": log}, config)

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if args.yes:
            answer = "y"
        elif args.logfile == "-" or not sys.stdin.isatty():
            answer = "n"  # stdin was used for the log, so we can't ask: safe default is NO
            print("note: non-interactive; not creating a ticket (use --yes)", file=sys.stderr)
        else:
            print(f"\nProposed fix:\n{payload['proposed_fix']}\n")
            answer = input("Create a Jira ticket? (y/n): ").strip().lower()
        result = graph.invoke(Command(resume=answer), config)

    # 3. Output: human-friendly by default, JSON for machines
    out = {
        "run_id": run_id,
        "category": result["triage"]["category"],
        "confidence": result["triage"]["confidence"],
        "root_cause": result["triage"]["root_cause"],
        "fix": result.get("fix"),
        "ticket": result.get("ticket"),
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"\n[{out['category']}] ({out['confidence']:.0%}) {out['root_cause']}")
        print(f"\nFix:\n{out['fix']}")
        print(f"\nTicket: {out['ticket'] or '-'}")

    get_client().flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
