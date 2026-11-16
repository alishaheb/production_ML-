"""Concurrent load test of the running API.

    python scripts/load_test.py --url http://127.0.0.1:8000 --concurrency 1 8 32

One row per request. Reports throughput and latency percentiles for each concurrency.
"""

import argparse
import asyncio
import json
import time

import httpx
import numpy as np
import pandas as pd


async def _run(url, path, rows, concurrency, total, headers):
    times, errors = [], 0
    counter = iter(range(total))
    async with httpx.AsyncClient(base_url=url, timeout=30, headers=headers,
                                 limits=httpx.Limits(max_connections=concurrency)) as client:
        async def worker():
            nonlocal errors
            for i in counter:
                start = time.perf_counter()
                r = await client.post(path, json={"instances": [rows[i % len(rows)]]})
                times.append((time.perf_counter() - start) * 1000)
                errors += r.status_code != 200
        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        elapsed = time.perf_counter() - t0
    return {"concurrency": concurrency, "requests": total, "errors": int(errors),
            "requests_per_second": round(total / elapsed, 1),
            **{f"p{q}_ms": round(float(np.percentile(times, q)), 1) for q in (50, 95, 99)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--rows", default="data/raw/telco_churn.csv")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--requests", type=int, default=1000)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--output", default="reports/load_test.json")
    args = ap.parse_args()
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    info = httpx.get(f"{args.url}/model-info", headers=headers).json()
    frame = pd.read_csv(args.rows)[info["features"]]
    for col in info["numeric_features"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    rows = json.loads(frame.head(500).to_json(orient="records"))
    out = {"model_version": info["model_version"], "results": {}}
    for path in ("/predict", "/explain"):
        out["results"][path] = [
            asyncio.run(_run(args.url, path, rows, c, args.requests, headers))
            for c in args.concurrency]
    print(json.dumps(out, indent=2))
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
