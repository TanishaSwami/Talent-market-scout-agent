import uuid
from pathlib import Path
from langgraph.types import Command
from .graph import build_graph


def main():
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"raw_request": input("Hiring request: ")}, config=config)
    while result.get("__interrupt__"):
        data = result["__interrupt__"][0].value
        print("Please clarify:")
        answers = {}
        for question in data["questions"]:
            print("- " + question)
            answer = input("Answer as field: value (role, location, seniority, work_mode, currency): ").strip()
            if ":" in answer:
                k, v = answer.split(":", 1)
                answers[k.strip().lower()] = v.strip()
            else:
                raise ValueError("Please include the field name, for example location: Austin, Texas")
        result = graph.invoke(Command(resume=answers), config=config)
    out = Path("output"); out.mkdir(exist_ok=True)
    (out/"market_brief.json").write_text(result["brief_json"], encoding="utf-8")
    (out/"market_brief.md").write_text(result["brief_markdown"], encoding="utf-8")
    print(result["brief_markdown"])
    print(f"\nSaved files in {out.resolve()}")


if __name__ == "__main__": main()