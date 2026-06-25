import argparse
import gzip
import heapq
import io
import json
import os
import sys
import time

from reasoning import build_reasoning
from scoring import score_candidate
from xlsx_writer import write_xlsx

TOP_N = 100
KEEP = TOP_N + 50


def open_candidates(path: str):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def rank(candidates_path: str, out_path: str) -> None:
    t0 = time.time()

    heap: list[tuple[float, str, dict]] = []
    n_seen = 0

    with open_candidates(candidates_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                cand = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_seen += 1

            scored = score_candidate(cand)
            cid = cand.get("candidate_id", "")
            payload = {"candidate": cand, "scored": scored}
            entry = (scored["score"], cid, payload)

            if len(heap) < KEEP:
                heapq.heappush(heap, entry)
            elif entry[:2] > heap[0][:2]:
                heapq.heapreplace(heap, entry)

    ordered = sorted(heap, key=lambda e: (-e[0], e[1]))[:TOP_N]

    write_submission(ordered, out_path)

    dt = time.time() - t0
    print(f"Scored {n_seen} candidates; wrote top {len(ordered)} to {out_path} "
          f"in {dt:.1f}s.", file=sys.stderr)
    if ordered:
        print(f"Score range: {ordered[0][0]:.4f} (rank 1) .. "
              f"{ordered[-1][0]:.4f} (rank {len(ordered)}).", file=sys.stderr)


def write_submission(ordered, out_path: str) -> None:
    header = ["candidate_id", "rank", "score", "reasoning"]
    rows = []
    for i, (score, cid, payload) in enumerate(ordered, start=1):
        reasoning = build_reasoning(payload["candidate"], payload["scored"], i)
        # rank as an integer cell, score as a numeric cell so they read back as
        # real numbers in Excel; id and reasoning as text.
        rows.append([cid, i, round(score, 6), reasoning])
    write_xlsx(out_path, header, rows)


def main() -> None:
    # Resolve defaults relative to this script so the IDE "Run" button (which
    # passes no arguments and may use any working directory) works out of the
    # box: candidates.jsonl lives one directory up, output goes here.
    here = os.path.dirname(os.path.abspath(__file__))
    default_candidates = os.path.join(here, "..", "candidates.jsonl")
    default_out = os.path.join(here, "submission.xlsx")

    ap = argparse.ArgumentParser(description="Rank Redrob candidates for the JD.")
    ap.add_argument("--candidates", default=default_candidates,
                    help="Path to candidates.jsonl (or .jsonl.gz). "
                         "Defaults to ../candidates.jsonl next to this script.")
    ap.add_argument("--out", default=default_out,
                    help="Output .xlsx path (default: submission.xlsx next to this script).")
    args = ap.parse_args()
    rank(args.candidates, args.out)


if __name__ == "__main__":
    main()
