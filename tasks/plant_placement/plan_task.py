import argparse, json
from task_logic import plan
if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--persona", choices=["A", "B"], default="A")
    print(json.dumps(plan(parser.parse_args().persona), indent=2))
