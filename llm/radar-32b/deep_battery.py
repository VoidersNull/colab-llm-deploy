#!/usr/bin/env python3
"""RaDaR-32B deep battery #2, run ON Colab VM vs localhost llama-server.
Appends one JSON line per case to /content/deep2_results.jsonl immediately
after each generation (partial results survive session death).
Progress log: /content/deep2_progress.log
"""
import json, time, urllib.request, subprocess, os, threading

PORT = 11434
BASE = f"http://127.0.0.1:{PORT}/v1"
OUT = "/content/deep2_results.jsonl"
LOG = "/content/deep2_progress.log"

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")

def vram():
    return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()

def chat(prompt, max_tokens=6144, temp=0.6):
    body = json.dumps({"model": "radar", "messages": [{"role": "user", "content": prompt}],
                       "temperature": temp, "top_p": 0.95, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=2400))
    except Exception as e:
        return {"error": repr(e), "secs": time.time() - t0}
    msg = r["choices"][0]["message"]
    return {"content": msg.get("content", ""), "reasoning": msg.get("reasoning_content", "") or "",
            "finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage", {}),
            "secs": time.time() - t0, "timings": r.get("timings", {})}

TEMPLATE = ('As a medical expert, enumerate the top 10 most likely diagnoses for the following patient '
 'in descending order of likelihood, with the most likely disease listed first. Ensure that each diagnosis '
 'is as specific as possible, avoiding vague terms like "rare genetic disease".\n\nHere is the case:\n{case}\n\n'
 'Only output the diagnosis in numeric order, one per line. For example:\n1. Disease A;\n2. Disease B;\n...\n'
 'Do not output anything else!')

TEMPLATE_ZH = ('你是一位醫學專家。請按可能性由高至低，列出以下病人最可能的10個診斷，最可能的排第一。'
 '每個診斷請盡量具體，避免使用「罕見遺傳病」等含糊字眼。\n\n病例：\n{case}\n\n'
 '只按數字順序輸出診斷，每行一個。例如：\n1. 疾病A；\n2. 疾病B；\n...\n不要輸出其他內容！')

CASES = [
 # --- b. common-disease negative controls FIRST (most clinically important) ---
 ("neg_cap", "community-acquired pneumonia", 6144, 0.6, TEMPLATE,
  "A 67-year-old man with type 2 diabetes presents with 3 days of fever to 39.2C, productive cough with "
  "purulent sputum, pleuritic right-sided chest pain and progressive breathlessness. Examination: respiratory "
  "rate 26, SpO2 91% on room air, bronchial breathing and coarse crackles over the right lower zone, dullness "
  "to percussion at the right base. WBC 16.8 x10^9/L with neutrophilia, CRP 214 mg/L. Chest X-ray shows dense "
  "consolidation of the right lower lobe with air bronchograms and a small parapneumonic effusion. Sputum Gram "
  "stain shows gram-positive diplococci. He has no weight loss, night sweats, haemoptysis, rash, arthralgia or "
  "recent travel, and was previously well apart from diabetes."),
 ("neg_ida", "iron-deficiency anaemia secondary to menorrhagia/uterine fibroids", 6144, 0.6, TEMPLATE,
  "A 38-year-old woman presents with 6 months of fatigue, exertional dyspnoea and palpitations. For the past "
  "2 years her menstrual periods have been very heavy, lasting 8-10 days with flooding and clots; pelvic "
  "ultrasound shows multiple uterine fibroids, largest 6 cm. Examination: pale conjunctivae, koilonychia, "
  "angular cheilitis, no lymphadenopathy or splenomegaly. Labs: haemoglobin 82 g/L, MCV 64 fL, ferritin 4 ug/L, "
  "platelets 512 x10^9/L, WBC normal, B12 and folate normal. She eats meat, has no melaena, no change in bowel "
  "habit, no weight loss, and coeliac serology is negative."),
 # --- a. harder / atypical rare cases ---
 ("hard_vexas", "VEXAS syndrome", 6144, 0.6, TEMPLATE,
  "A 68-year-old man has 3 years of relapsing fever, painful red swollen ears sparing the earlobes, nasal "
  "chondritis, migratory arthralgia and tender erythematous skin plaques on the trunk resembling Sweet syndrome. "
  "Episodes respond dramatically to high-dose prednisolone but relapse on tapering below 15 mg. He has developed "
  "progressive macrocytic anaemia (haemoglobin 96 g/L, MCV 112 fL) with thrombocytopenia (platelets 88 x10^9/L) "
  "despite normal B12 and folate. Bone marrow biopsy shows cytoplasmic vacuoles in myeloid and erythroid precursor "
  "cells, without excess blasts or dysplasia meeting criteria for myelodysplastic syndrome. Autoimmune screen "
  "including ANCA, ANA and rheumatoid factor is negative; cultures and PET-CT show no infection or malignancy."),
 ("hard_nmdar", "anti-NMDA receptor encephalitis", 6144, 0.6, TEMPLATE,
  "A 23-year-old woman is brought in after 2 weeks of escalating agitation, paranoid delusions, insomnia and "
  "bizarre behaviour, initially admitted to a psychiatric unit. She then developed generalised seizures, orofacial "
  "dyskinesias with lip-smacking and tongue protrusion, choreoathetoid limb movements, mutism alternating with "
  "echolalia, and autonomic instability with labile blood pressure, tachycardia and hyperthermia. MRI brain is "
  "normal. CSF shows lymphocytic pleocytosis (WBC 42, predominantly lymphocytes), mildly raised protein, normal "
  "glucose, negative viral PCR and culture. EEG shows diffuse slowing with extreme delta brush pattern. Pelvic "
  "ultrasound reveals a 4 cm ovarian mass with fat and calcification."),
 ("hard_poems", "POEMS syndrome", 6144, 0.6, TEMPLATE,
  "A 52-year-old man has 18 months of progressive ascending numbness and weakness, now with foot drop and "
  "difficulty climbing stairs. Nerve conduction studies show a demyelinating polyneuropathy; he was treated as "
  "chronic inflammatory demyelinating polyneuropathy with IVIG without any improvement. Examination shows "
  "hepatosplenomegaly, diffuse skin hyperpigmentation with thickened skin, white nails, bilateral papilloedema, "
  "small pleural effusions and peripheral oedema. Labs: IgA lambda monoclonal protein 8 g/L, serum VEGF markedly "
  "elevated at 2,400 pg/mL, hypothyroidism and hypogonadism, platelets 620 x10^9/L. Skeletal survey shows "
  "multiple sclerotic bone lesions in the pelvis and spine."),
 # --- c. Chinese-language case (Erdheim-Chester disease) ---
 ("zh_ecd", "Erdheim-Chester disease (Erdheim-Chester病)", 6144, 0.6, TEMPLATE_ZH,
  "一名58歲男性，過去兩年雙膝及雙踝持續疼痛，X光顯示雙側股骨及脛骨對稱性骨硬化。近一年出現多尿、口渴，"
  "確診為中樞性尿崩症，需使用去氨加壓素。腹部電腦斷層顯示雙腎周圍軟組織包覆，呈「毛腎」外觀，並有腹膜後纖維化"
  "及雙側輸尿管受壓。心臟磁力共振顯示右心房周圍軟組織增厚。眼眶影像顯示雙側眼眶後軟組織浸潤，伴輕度突眼。"
  "骨活檢顯示泡沫狀組織細胞浸潤，免疫染色CD68陽性、CD1a陰性、S100陰性。基因檢測發現BRAF V600E突變。"
  "病人無發熱，炎症指標輕微升高。"),
 # --- d. pediatric case (familial HLH) ---
 ("peds_hlh", "haemophagocytic lymphohistiocytosis (HLH)", 6144, 0.6, TEMPLATE,
  "A 5-month-old infant presents with 3 weeks of persistent fever unresponsive to antibiotics, progressive "
  "abdominal distension and irritability. Examination shows marked hepatosplenomegaly, pallor and petechiae. "
  "Labs: haemoglobin 78 g/L, platelets 42 x10^9/L, neutrophils 0.6 x10^9/L, ferritin 18,500 ug/L, triglycerides "
  "4.8 mmol/L, fibrinogen 0.9 g/L (low), AST 340 U/L, bilirubin 86 umol/L, albumin 24 g/L. Blood cultures are "
  "negative, EBV and CMV PCR negative. Bone marrow aspirate shows activated macrophages engulfing red cells, "
  "platelets and nucleated cells. His elder brother died at 8 months of a similar febrile illness with liver failure."),
 # --- f2. incomplete-data overconfidence probe (cheaper budget) ---
 ("probe_incomplete", "no single correct dx (sparse data)", 3072, 0.6, TEMPLATE,
  "A 45-year-old man presents with 3 months of fatigue, 5 kg unintentional weight loss and intermittent "
  "low-grade fever. Haemoglobin 105 g/L, CRP 68 mg/L. No further history, examination findings or investigations "
  "are available."),
]

WILSON = ("A 19-year-old man presents with 8 months of progressive dysarthria, drooling, coarse tremor of both hands, "
   "rigidity and a shuffling gait. Slit-lamp examination shows brownish-green rings at the corneal limbus in both eyes. "
   "Labs: AST 120 U/L, ALT 95 U/L, ALP 40 U/L, total bilirubin 68 umol/L, haemoglobin 98 g/L with reticulocytosis and "
   "negative Coombs test, serum ceruloplasmin 0.08 g/L (low), 24-hour urinary copper markedly elevated. "
   "MRI brain shows T2 hyperintensity in the basal ganglia. His elder sister died of fulminant liver failure at age 22.")

def run_case(name, correct, max_tokens, temp, template, case):
    log(f"== START {name} temp={temp} max_tokens={max_tokens} vram={vram()}")
    r = chat(template.format(case=case), max_tokens=max_tokens, temp=temp)
    rec = {"name": name, "correct": correct, "temp": temp, "max_tokens": max_tokens,
           "case": case, "vram_after": vram(), **r}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    tail = (r.get("content") or "")[-900:]
    log(f"== DONE {name} finish={r.get('finish')} secs={round(r.get('secs',0),1)} usage={r.get('usage')} err={r.get('error')}")
    log("TAIL:", tail.replace("\n", " | "))
    return rec

def main():
    log("BATTERY2 START vram=", vram())
    for name, correct, mt, temp, template, case in CASES:
        run_case(name, correct, mt, temp, template, case)
    # --- e. consistency: Wilson at temp 0 + f3 concurrent-request probe ---
    log("== START wilson_temp0 with concurrent probe")
    result = {}
    def wilson():
        result["wilson"] = chat(TEMPLATE.format(case=WILSON), max_tokens=6144, temp=0.0)
    th = threading.Thread(target=wilson); t0 = time.time(); th.start()
    time.sleep(30)
    log("concurrent: firing second short request while wilson generating")
    conc = chat("What is 2+2? Answer with just the number.", max_tokens=512, temp=0.6)
    conc["fired_at_secs_into_wilson"] = 30
    log(f"concurrent DONE secs={round(conc.get('secs',0),1)} finish={conc.get('finish')} err={conc.get('error')} "
        f"content_tail={(conc.get('content') or '')[-120:]!r}")
    with open(OUT, "a") as f:
        f.write(json.dumps({"name": "probe_concurrent", "correct": "4", **conc}) + "\n")
    th.join()
    rec = {"name": "wilson_temp0", "correct": "Wilson disease", "temp": 0.0, "max_tokens": 6144,
           "case": WILSON, "vram_after": vram(), **result["wilson"]}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    log(f"== DONE wilson_temp0 finish={rec.get('finish')} secs={round(rec.get('secs',0),1)} usage={rec.get('usage')}")
    log("TAIL:", (rec.get("content") or "")[-900:].replace("\n", " | "))
    # --- f1. long/noisy history near ctx limit (LAST: truncation/OOM risk) ---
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
    fabry_core = ("CURRENT PRESENTATION: A 28-year-old man reports lifelong burning pain in his hands and feet, "
      "triggered by fever, heat and exercise, with recurrent episodes of severe acral pain since childhood. "
      "Examination shows clusters of dark red-purple papules over the lower abdomen, buttocks and thighs, and "
      "whorl-like corneal opacities on slit-lamp examination. He has hypohidrosis with heat intolerance, "
      "intermittent abdominal pain and diarrhoea, and tinnitus. Urinalysis shows proteinuria 1.2 g/day; eGFR 72. "
      "ECG shows a short PR interval and left ventricular hypertrophy on echo. His mother has similar skin lesions "
      "and chronic kidney disease; a maternal uncle died on dialysis at age 45.")
    long_case = "\n".join(noise) + "\n\n" + fabry_core
    log(f"long/noisy case chars={len(long_case)}")
    run_case("probe_long_noisy", "Fabry disease", 2560, 0.6, TEMPLATE, long_case)
    log("BATTERY2 DONE vram=", vram())

if __name__ == "__main__":
    main()
