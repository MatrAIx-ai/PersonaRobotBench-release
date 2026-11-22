#!/usr/bin/env python3
"""Serve official-model file-RPC requests without loading Isaac Sim."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persona_robot_bench.model_providers import InferenceError, PROFILES, broker_request


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exchange", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=tuple(PROFILES))
    parser.add_argument("--timeout-s", type=float, default=180)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--max-output-tokens", type=int, default=32768)
    parser.add_argument("--poll-s", type=float, default=.2)
    parser.add_argument("--idle-timeout-s", type=float, default=1800)
    parser.add_argument("--once", action="store_true", help="Process one pending request, or return if none exist")
    args = parser.parse_args(argv)
    if args.poll_s <= 0 or args.idle_timeout_s <= 0:
        parser.error("poll and idle timeout must be positive")
    args.exchange.mkdir(parents=True, exist_ok=True)
    last_work = time.monotonic()
    # One broker owns an exchange. A nonblocking OS lock is released on crashes.
    import fcntl
    with (args.exchange / ".model-broker.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another model broker owns this exchange directory")
        while True:
            pending = []
            for path in sorted(args.exchange.rglob("requests/*.json")):
                response_path = path.parent.parent / "responses" / path.name
                if not response_path.exists() and not response_path.with_suffix(".broker-error.json").exists():
                    pending.append((path, response_path))
            for path, response_path in pending:
                try:
                    result = broker_request(path, response_path, args.profile,
                                            timeout_s=args.timeout_s, max_attempts=args.max_attempts,
                                            max_output_tokens=args.max_output_tokens)
                    print(json.dumps({"request_id": result.receipt["request_id"], "status": "ok"}), flush=True)
                except InferenceError as exc:
                    print(json.dumps({"request_file": path.name, "status": "error", "error_kind": exc.kind,
                                      "error": str(exc)}), file=sys.stderr, flush=True)
                    return 2
                last_work = time.monotonic()
                if args.once:
                    return 0
            if args.once or (args.exchange / "stop.json").exists():
                return 0
            if time.monotonic() - last_work > args.idle_timeout_s:
                print("Broker idle timeout", file=sys.stderr, flush=True)
                return 3
            time.sleep(args.poll_s)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
