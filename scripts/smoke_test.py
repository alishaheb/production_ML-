"""Smoke test of a running API. CI/CD runs it against the container and after each deploy.

    python scripts/smoke_test.py --url http://127.0.0.1:8000 [--api-key KEY] [--expect-uplift]

It builds a valid request from /model-info, so it works for any dataset. Exit code 1 = fail.
"""

import argparse
import math
import sys

import httpx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--expect-uplift", action="store_true")
    ap.add_argument("--expect-version", default=None)
    args = ap.parse_args()
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    failures = []

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail and not ok else ""))
        if not ok:
            failures.append(name)

    with httpx.Client(base_url=args.url, headers=headers, timeout=30) as c:
        check("health", c.get("/health").json() == {"status": "ok"})
        info = c.get("/model-info").json()
        check("model-info", "model_version" in info, str(info)[:200])
        if args.expect_version:
            check("expected model version", info.get("model_version") == args.expect_version,
                  info.get("model_version"))
        row = {f: 1.0 for f in info["numeric_features"]}       # other fields stay missing
        r = c.post("/predict", json={"instances": [row], "ids": ["smoke-1"]})
        check("predict status", r.status_code == 200, r.text[:200])
        p = r.json()["predictions"][0]["probability"]
        check("probability in [0, 1]", 0.0 <= p <= 1.0)
        e = c.post("/explain", json={"instances": [row]}).json()["explanations"][0]
        total = e["base_value"] + sum(x["shap"] for x in e["contributions"])
        check("SHAP adds to the prediction", abs(1 / (1 + math.exp(-total)) - p) < 1e-6)
        check("bad input is refused",
              c.post("/predict", json={"instances": [{"no_such_field": 1}]}).status_code == 422)
        check("metrics", "http_requests_total" in c.get("/metrics").text)
        if args.expect_uplift:
            r = c.post("/decide", json={"instances": [row], "top_k": 100})
            check("decide status", r.status_code == 200, r.text[:200])
            if r.status_code == 200:
                d = r.json()["decisions"][0]
                total = d["benefit_base_value"] + sum(x["shap"] for x in d["benefit_drivers"]) \
                    + d["other_features_shap"]
                check("benefit SHAP adds to the benefit", abs(total - d["benefit"]) < 1e-5)
                check("decision follows the profit rule",
                      (d["decision"] == "offer") == (d["expected_profit_of_offer"] > 0))
    if args.api_key:
        check("request with no key is refused",
              httpx.post(f"{args.url}/predict", json={"instances": [{}]}).status_code == 401)
    print("SMOKE TEST " + ("FAILED: " + ", ".join(failures) if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
