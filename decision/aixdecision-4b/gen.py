"""Ask aiXdecision-4B decisions (VM-side client for POST /v1/decisions).

Reads /content/gen_config.json if present:
  {"input": "<evidence text>", "questions": [ {...}, ... ]}
otherwise runs the proven live example (login fix: predicate + choice
+ score in one request, 1.28s on T4). Question types:
  predicate {type,name,instructions}
  choice    {type,name,instructions,choices:[{value,description}]}
  score     {type,name,instructions,levels:[{label,description}]}
Writes /content/aixdecision_result.json; prints answers+probabilities.
Batching many questions over one shared context is cheap (20 questions
4.47s). Score-type exact levels are weak — recalibrate per task; see
docs/aixdecision-4b-deep-test.md.
"""
import json
import os
import time
import urllib.request

DEFAULT = {
    "input": ("Goal: deliver login fix. Acceptance: unit+integration "
              "pass. Observations: code updated, unit passed, "
              "integration not run."),
    "questions": [
        {"type": "predicate", "name": "verified_complete",
         "instructions": "Do observations show all acceptance "
                         "criteria met?"},
        {"type": "choice", "name": "next_action",
         "instructions": "Choose next action.",
         "choices": [
             {"value": "run_integration",
              "description": "Run pending integration tests"},
             {"value": "declare_complete",
              "description": "Declare complete now"},
             {"value": "edit_colors",
              "description": "Change UI colors"}]},
        {"type": "score", "name": "evidence",
         "instructions": "How strong is evidence the fix is ready?",
         "levels": [{"label": l, "description": l} for l in
                    ["none", "weak", "moderate", "strong",
                     "conclusive"]]},
    ],
}


def ask(inp, questions):
    body = json.dumps({"model": "aiXdecision-261115", "input": inp,
                       "questions": questions}).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8090/v1/decisions", data=body,
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    return out, round(time.time() - t0, 2)


def main():
    cfg = DEFAULT
    if os.path.exists("/content/gen_config.json"):
        cfg = json.load(open("/content/gen_config.json"))
    out, dt = ask(cfg["input"], cfg["questions"])
    print("latency", dt)
    print(json.dumps(out, indent=1))
    json.dump({"latency": dt, "out": out},
              open("/content/aixdecision_result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
