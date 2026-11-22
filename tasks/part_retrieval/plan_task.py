import argparse
import json
from task_logic import PERSONAS, plan
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", choices=tuple(PERSONAS), default="A")
    print(json.dumps(plan(parser.parse_args().persona), indent=2))
