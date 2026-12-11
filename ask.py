import argparse
from pipeline import build_pipeline, ask_with_pipeline

def main():
    parser = argparse.ArgumentParser(description="Ask questions about your scanned/image PDF.")
    parser.add_argument("question", nargs="+", help="Question to ask")
    args = parser.parse_args()
    pipeline = build_pipeline()
    ask_with_pipeline(" ".join(args.question), pipeline)

if __name__ == "__main__":
    main()
