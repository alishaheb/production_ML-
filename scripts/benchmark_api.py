"""Sequential latency of the running API, one row per request.

    python scripts/benchmark_api.py --url http://127.0.0.1:8000 --n 500 --rows data.csv
"""

import argparse
import json
import time

import httpx
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--rows", default="data/raw/telco_churn.csv")
    ap.add_argument("--output", default="reports/latency.json")
    args = ap.parse_args()

    with httpx.Client(base_url=args.url, timeout=10) as client:
        info = client.get("/model-info").json()
        frame = pd.read_csv(args.rows)[info["features"]]
        for col in info["numeric_features"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        rows = json.loads(frame.head(args.n).to_json(orient="records"))
        out = {"n_requests": len(rows), "rows_per_request": 1}
        for path in ("/predict", "/explain"):
            for row in rows[:20]:  # warm-up
                client.post(path, json={"instances": [row]})
            times = []
            for row in rows:
                start = time.perf_counter()
                client.post(path, json={"instances": [row]}).raise_for_status()
                times.append((time.perf_counter() - start) * 1000)
            out[path] = {f"p{q}_ms": round(float(np.percentile(times, q)), 2)
                         for q in (50, 95, 99)}
    print(json.dumps(out, indent=2))
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
