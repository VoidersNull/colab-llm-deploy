#!/usr/bin/env python3
"""RaDaR battery #3: loop-truncation fixes. Runs ON Colab VM.
Reads /content/battery3_queue.json (list of jobs), appends one JSON line
per generation to /content/battery3_results.jsonl immediately.
Job: {name, case_key, template: top10|top5, max_tokens, temp, extra:{}}
Cases imported from deep_battery.py (exact vignettes from battery #2).
"""
import json, time, urllib.request, subprocess, re, collections, sys
sys.path.insert(0, "/content")
from deep_battery import CASES, WILSON, TEMPLATE

PORT = 11434
BASE = f"http://127.0.0.1:{PORT}/v1"
OUT = "/content/battery3_results.jsonl"
LOG = "/content/battery3_progress.log"

CASEMAP = {name: (correct, case) for name, correct, mt, temp, tpl, case in CASES}
CASEMAP["wilson"] = ("Wilson disease", WILSON)

def fabry_long():
    noise = []
    for i in range(28):
        noise.append(
            f"Visit note {2018+i%8}-{1+i%12:02d}: routine review. Blood pressure {118+i%20}/{72+i%12}, pulse {64+i%18}, "
            f"BMI {23+i%6}.{i%10}. Medication list reviewed: multivitamin, occasional paracetamol, antihistamine in spring. "
            f"Past history includes appendicectomy at age {9+i%14}, tonsillectomy in childhood, mild eczema, "
            f"seasonal allergic rhinitis, a wrist sprain in {2015+i%9}, and dental fillings. Family history: father "
            f"hypertension, mother osteoarthritis, sister migraine, brother healthy. Social: office worker, "
            f"non-smoker, alcohol {2+i%8} units/week, exercises twice weekly. Routine bloods unremarkable apart from "
            f"borderline cholesterol {4.6+ (i%10)/10:.1f} mmol/L. Vaccinations up to date. No new concerns raised. "
            f"Advice given on diet, sleep hygiene and posture at desk. Follow-up in 12 months or sooner if symptoms change.")
    return "\n".join(noise) + "\n\n" + FABRY_CORE

FABRY_CORE = ("CURRENT PRESENTATION: A 28-year-old man reports lifelong burning pain in his hands and feet, "
  "triggered by fever, heat and exercise, with recurrent episodes of severe acral pain since childhood. "
  "Examination shows clusters of dark red-purple papules over the lower abdomen, buttocks and thighs, and "
  "whorl-like corneal opacities on slit-lamp examination. He has hypohidrosis with heat intolerance, "
  "intermittent abdominal pain and diarrhoea, and tinnitus. Urinalysis shows proteinuria 1.2 g/day; eGFR 72. "
  "ECG shows a short PR interval and left ventricular hypertrophy on echo. His mother has similar skin lesions "
  "and chronic kidney disease; a maternal uncle died on dialysis at age 45.")
CASEMAP["fabry_long"] = ("Fabry disease", fabry_long())
CASEMAP["fabry_trimmed"] = ("Fabry disease", FABRY_CORE)

KEYWORDS = {
    "neg_ida": ["iron", "menorrhagia", "fibroid"],
    "wilson": ["wilson"],
    "hard_vexas": ["vexas"],
    "hard_poems": ["poems"],
    "fabry_long": ["fabry"],
    "fabry_trimmed": ["fabry"],
}

def template(n):
    return ('As a medical expert, enumerate the top %d most likely diagnoses for the following patient '
     'in descending order of likelihood, with the most likely disease listed first. Ensure that each diagnosis '
     'is as specific as possible, avoiding vague terms like "rare genetic disease".\n\nHere is the case:\n{case}\n\n'
     'Only output the diagnosis in numeric order, one per line. For example:\n1. Disease A;\n2. Disease B;\n...\n'
     'Do not output anything else!') % n

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")

def vram():
    return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()

def score(content, case_key):
    """Parse final list after </think>; rank of correct dx; loop metrics."""
    if "</think>" in content:
        think, final = content.split("</think>", 1)
    else:
        think, final = content, ""
    items = []
    for line in final.strip().splitlines():
        m = re.match(r"\s*(\d+)[.)]\s*(.+)", line)
        if m:
            items.append((int(m.group(1)), m.group(2).strip().rstrip(";")))
    rank = None
    kws = KEYWORDS.get(case_key, [])
    for num, text in items:
        if any(k in text.lower() for k in kws):
            rank = num
            break
    # loop metric: most-repeated word 8-gram in think trace
    words = think.lower().split()
    grams = collections.Counter(tuple(words[i:i+8]) for i in range(max(0, len(words)-8)))
    top_gram, top_count = (grams.most_common(1)[0] if grams else ((), 0))
    return {"list_emitted": len(items) >= 3, "n_items": len(items),
            "items": [t for _, t in items], "rank": rank,
            "think_chars": len(think), "final_chars": len(final),
            "max_8gram_repeat": top_count,
            "top_8gram": " ".join(top_gram)[:160]}

def run_job(job):
    name, case_key = job["name"], job["case_key"]
    correct, case = CASEMAP[case_key]
    n = 5 if job.get("template") == "top5" else 10
    prompt = template(n).format(case=case)
    body = {"model": "radar", "messages": [{"role": "user", "content": prompt}],
            "temperature": job.get("temp", 0.6), "top_p": 0.95,
            "max_tokens": job.get("max_tokens", 6144)}
    body.update(job.get("extra", {}))
    log(f"== START {name} case={case_key} top{n} max_tokens={body['max_tokens']} "
        f"temp={body['temperature']} extra={job.get('extra',{})} vram={vram()}")
    req = urllib.request.Request(BASE + "/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=2400))
        msg = r["choices"][0]["message"]
        rec = {"name": name, "case_key": case_key, "correct": correct,
               "template": f"top{n}", "max_tokens": body["max_tokens"],
               "temp": body["temperature"], "extra": job.get("extra", {}),
               "content": msg.get("content", ""),
               "finish": r["choices"][0].get("finish_reason"),
               "usage": r.get("usage", {}), "timings": r.get("timings", {}),
               "secs": round(time.time() - t0, 1), "vram_after": vram()}
        rec["score"] = score(rec["content"], case_key)
    except Exception as e:
        rec = {"name": name, "case_key": case_key, "error": repr(e),
               "secs": round(time.time() - t0, 1)}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    s = rec.get("score", {})
    log(f"== DONE {name} finish={rec.get('finish')} secs={rec.get('secs')} "
        f"usage={rec.get('usage')} list={s.get('list_emitted')} n={s.get('n_items')} "
        f"rank={s.get('rank')} 8gram_repeat={s.get('max_8gram_repeat')} err={rec.get('error')}")
    log("ITEMS:", " | ".join(s.get("items", []))[:600])
    return rec

if __name__ == "__main__":
    queue = json.load(open("/content/battery3_queue.json"))
    log(f"BATTERY3 queue={len(queue)} jobs vram={vram()}")
    for job in queue:
        run_job(job)
    log("BATTERY3 QUEUE DONE vram=", vram())
