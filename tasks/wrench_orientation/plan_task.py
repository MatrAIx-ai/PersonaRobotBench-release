import argparse
import json
from task_logic import PERSONAS, plan
p = argparse.ArgumentParser()
p.add_argument("--persona", choices=tuple(PERSONAS), default="A")
if __name__ == "__main__":
    print(json.dumps(plan(p.parse_args().persona), indent=2))
