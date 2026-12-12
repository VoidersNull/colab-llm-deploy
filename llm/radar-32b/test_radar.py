#!/usr/bin/env python3
"""RaDaR-32B live test, run ON the Colab VM against localhost llama-server."""
import json, time, urllib.request, subprocess, sys

PORT = 11434
BASE = f"http://127.0.0.1:{PORT}/v1"

def vram():
    out = subprocess.run(["nvidia-smi","--query-gpu=memory.used,memory.total","--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return out

def chat(prompt, max_tokens=4096, temp=0.6, stream=False):
    body = json.dumps({"model":"radar","messages":[{"role":"user","content":prompt}],
                       "temperature":temp,"top_p":0.95,"max_tokens":max_tokens,
                       "stream":stream}).encode()
    req = urllib.request.Request(BASE+"/chat/completions", data=body,
                                 headers={"Content-Type":"application/json"})
    t0=time.time()
    if not stream:
        r=json.load(urllib.request.urlopen(req, timeout=1800))
        dt=time.time()-t0
        msg=r["choices"][0]["message"]
        usage=r.get("usage",{})
        return {"content":msg.get("content",""),"reasoning":msg.get("reasoning_content","") or "",
                "finish":r["choices"][0].get("finish_reason"),"usage":usage,"secs":dt,
                "timings":r.get("timings",{})}
    # streaming: measure TTFT + survive long generation
    ttft=None; chunks=[]; usage={}
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for line in resp:
            line=line.decode(errors="ignore").strip()
            if not line.startswith("data:"): continue
            data=line[5:].strip()
            if data=="[DONE]": break
            try: j=json.loads(data)
            except Exception: continue
            if j.get("usage"): usage=j["usage"]
            d=(j.get("choices") or [{}])[0].get("delta",{})
            txt=(d.get("content") or "")+(d.get("reasoning_content") or "")
            if txt and ttft is None: ttft=time.time()-t0
            chunks.append(txt)
    return {"content":"".join(chunks),"ttft":ttft,"secs":time.time()-t0,"usage":usage}

TEMPLATE = ('As a medical expert, enumerate the top 10 most likely diagnoses for the following patient '
 'in descending order of likelihood, with the most likely disease listed first. Ensure that each diagnosis '
 'is as specific as possible, avoiding vague terms like "rare genetic disease".\n\nHere is the case:\n{case}\n\n'
 'Only output the diagnosis in numeric order, one per line. For example:\n1. Disease A;\n2. Disease B;\n...\n'
 'Do not output anything else!')

CASES = {
 "wilson": ("A 19-year-old man presents with 8 months of progressive dysarthria, drooling, coarse tremor of both hands, "
   "rigidity and a shuffling gait. Slit-lamp examination shows brownish-green rings at the corneal limbus in both eyes. "
   "Labs: AST 120 U/L, ALT 95 U/L, ALP 40 U/L, total bilirubin 68 umol/L, haemoglobin 98 g/L with reticulocytosis and "
   "negative Coombs test, serum ceruloplasmin 0.08 g/L (low), 24-hour urinary copper markedly elevated. "
   "MRI brain shows T2 hyperintensity in the basal ganglia. His elder sister died of fulminant liver failure at age 22."),
 "fabry": ("A 28-year-old man reports lifelong burning pain in his hands and feet, triggered by fever, heat and exercise, "
   "with recurrent episodes of severe acral pain since childhood. Examination shows clusters of dark red-purple papules "
   "over the lower abdomen, buttocks and thighs, and whorl-like corneal opacities on slit-lamp examination. "
   "He has hypohidrosis with heat intolerance, intermittent abdominal pain and diarrhoea, and tinnitus. "
   "Urinalysis shows proteinuria 1.2 g/day; eGFR 72. ECG shows a short PR interval and left ventricular hypertrophy on echo. "
   "His mother has similar skin lesions and chronic kidney disease; a maternal uncle died on dialysis at age 45."),
 "aip": ("A 24-year-old woman presents with her third episode in 6 months of severe diffuse abdominal pain with vomiting "
   "and constipation, precipitated each time by fasting and the luteal phase of her menstrual cycle, once after starting a "
   "barbiturate. Examination shows tachycardia, hypertension 168/102, diffuse abdominal tenderness without peritonism, "
   "and proximal muscle weakness in both legs with reduced reflexes. Sodium 118 mmol/L. CT abdomen is normal. "
   "Her urine, left standing in a sample pot, turned dark reddish-brown. She has episodes of anxiety and confusion during attacks."),
}

def main():
    results={}
    print("VRAM before:", vram(), flush=True)
    print("== SMOKE ==", flush=True)
    r=chat("What is 2+2? Answer with just the number.", max_tokens=2048)
    print(json.dumps({k:(v[:500] if isinstance(v,str) else v) for k,v in r.items()}, indent=1), flush=True)
    print("VRAM after smoke:", vram(), flush=True)
    results["smoke"]=r
    for name,case in CASES.items():
        print(f"== CASE {name} ==", flush=True)
        r=chat(TEMPLATE.format(case=case), max_tokens=6144)
        print("finish",r["finish"],"secs",round(r["secs"],1),"usage",r["usage"],"timings",r.get("timings"), flush=True)
        print("REASONING chars",len(r["reasoning"]),"head:",r["reasoning"][:300].replace("\n"," "), flush=True)
        print("CONTENT:\n"+r["content"], flush=True)
        print("VRAM:",vram(),flush=True)
        results[name]=r
    print("== STREAM/LONG PROBE ==", flush=True)
    r=chat(TEMPLATE.format(case=CASES["wilson"]), max_tokens=6144, stream=True)
    print("ttft",r["ttft"],"secs",round(r["secs"],1),"usage",r["usage"],"chars",len(r["content"]),flush=True)
    print("TAIL:\n"+r["content"][-1200:],flush=True)
    print("VRAM final:",vram(),flush=True)
    results["stream_wilson"]=r
    with open("/content/radar_results.json","w") as f: json.dump(results,f,indent=1)
    print("DONE",flush=True)

if __name__=="__main__":
    main()
