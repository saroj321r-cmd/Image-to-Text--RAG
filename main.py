import argparse
from pipeline import build_pipeline, ask_with_pipeline
from evaluate import evaluate

def main():
    parser = argparse.ArgumentParser(description="Image-to-Text RAG project")
    parser.add_argument("command", choices=["index", "ask", "evaluate"])
    parser.add_argument("question", nargs="*")
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate()
        return
    pipeline = build_pipeline()
    if args.command == "ask":
        if not args.question:
            parser.error("ask command requires a question, e.g. python main.py ask \"What is the leave policy?\"")
        ask_with_pipeline(" ".join(args.question), pipeline)
    else:
        print("\nIndexing completed. Ask: python main.py ask \"your question\"")

if __name__ == "__main__":
    main()
