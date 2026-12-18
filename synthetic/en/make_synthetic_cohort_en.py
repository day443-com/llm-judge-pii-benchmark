#!/usr/bin/env python3
"""Deterministic generator of a fully synthetic mini-cohort of 200 de-identified clinical records (English version).

This is a parallel translation of make_synthetic_cohort.py (Ukrainian; same seed 443, 200 documents, 30 patients,
same patient_id / document_id ranges, same sequence of random draws), so record i here is the counterpart of record i
of the Ukrainian set: same patient, conditions, dates, lab values, document kind and placeholder types/indices.
Text-length-dependent decisions of the "fill up to the target length" loop (which depend on the length of the
Ukrainian text) are replayed from a recorded trace (FILL_TRACE) instead of being recomputed on English text, so the
random stream stays in lockstep with the Ukrainian generator.

Everything is invented from templates (standard library only). No real data was used or read.
Personal data appears only as typed placeholders [PATIENT_1] [PERSON_1] [RELATIVE_1] [NUMBER_1] [ADDRESS_1]
[PHONE_1] [EMAIL_1]. Open by policy: dates of birth, staff names (invented surnames), the fictional clinic,
internal record numbers.

Usage: python make_synthetic_cohort_en.py OUT.jsonl.gz
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import random
import re
import sys
from collections import Counter

SEED = 443
N_DOCS = 200
N_PAT = 30

CLINIC = "Example Medical Centre"
CLINIC_ADDR = "1 Tykha Levada St, Verbohrad"
CLINIC_TEL = "+380 00 000 00 12"

# invented surnames: syllable combinations (transliterated; same draws as the Ukrainian generator)
_S1 = ["Var", "Lis", "Hor", "Zir", "Kvit", "Bur", "Lad", "Myr", "Syv", "Tov", "Khvyl", "Hron", "Pel", "Dzvin",
       "Kryn", "Yasen", "Verb", "Luzh", "Stezh", "Ole"]
_S2 = ["e", "yan", "iev", "ov", "yn", "a", "iv", "ach"]
_S3 = ["chuk", "ko", "ets", "ay", "yk", "un"]
# very common real surnames (transliterated): never produced, checked in self_check
COMMON50 = {"Shevchenko", "Kovalenko", "Bondarenko", "Tkachenko", "Kravchenko", "Koval", "Oliynyk", "Shevchuk", "Polishchuk",
            "Boyko", "Tkachuk", "Moroz", "Marchenko", "Kravchuk", "Melnyk", "Petrenko", "Lysenko", "Melnychuk",
            "Kuzmenko", "Savchuk", "Rudenko", "Honcharenko", "Bondar", "Klymenko", "Pavlenko", "Savchenko", "Ivanov",
            "Kharchenko", "Mazur", "Martynyuk", "Hrytsenko", "Yakovenko", "Popovych", "Levchenko", "Romanyuk", "Fedorenko",
            "Havrylyuk", "Tymoshenko", "Lytvynenko", "Dmytrenko", "Prykhodko", "Sydorenko", "Petruk", "Humenyuk",
            "Kozak", "Zakharchenko", "Ostapchuk", "Pavlyuk", "Kovalchuk", "Ivanenko", "Myronenko"}
SPEC = ["Cardiologist", "Internist", "Endocrinologist", "Neurologist", "Gastroenterologist", "Pulmonologist",
        "Orthopedic traumatologist", "Surgeon", "Otolaryngologist", "Ophthalmologist", "Dermatologist",
        "Family physician", "Urologist", "Gynecologist"]
INIT = ["A", "B", "V", "H", "D", "E", "Ye", "I", "K", "L", "M", "N", "O", "P", "R", "S", "T", "Yu", "Ya"]  # 19, as in the Ukrainian set


def surname(rng):
    while True:
        s = rng.choice(_S1) + rng.choice(_S2) + rng.choice(_S3)
        if s not in COMMON50:
            return s


def doc_name(rng):
    return f"{surname(rng)} {rng.choice(INIT)}.{rng.choice(INIT)}."


# recorded decisions of the length-driven fill-up loop of the Ukrainian generator, one run-length string per document
# (a/b/c = append candidate 0/1/2, B = stop before drawing, X = draw then stop, N = draw and skip; digits = repeat count)
FILL_TRACE = [
    "bX", "aB", "a4N76", "X", "N7aX",
    "X", "B", "X", "abX", "a2caX",
    "cb2cbcba3X", "X", "abcabab2ac2abcba4b2a2bX", "c2N78", "acb2a2X",
    "bN8aX", "X", "ca2c2abaX", "b4X", "bB",
    "b2X", "cN52bX", "ca2X", "bN79", "ab2B",
    "bcaX", "cacbabac4b2c2X", "a2c2bN75", "bc2bac2acb2aX", "X",
    "b3aB", "B", "bcbabX", "X", "abcbcb3a2cB",
    "a2cacbcb2c2abaB", "bcaN3bX", "cX", "N80", "bcaNcX",
    "bB", "X", "X", "abN78", "X",
    "cbB", "cbcaB", "baX", "abX", "abacabaca2b2acab3cacacb2cB",
    "X", "bN79", "acX", "X", "X",
    "X", "X", "N80", "cbaba3X", "cN79",
    "cabaX", "ab2ca3b3cab3X", "X", "X", "ca2bX",
    "cbX", "cX", "bN2aB", "X", "babcbX",
    "aba2caB", "bcX", "X", "X", "N80",
    "cX", "bN3cX", "aB", "bcbX", "X",
    "aX", "X", "X", "X", "ba3bcba2bcX",
    "caB", "a2cX", "X", "c4aB", "cX",
    "aX", "X", "NaB", "b2a2X", "abcX",
    "caNaX", "X", "X", "X", "cbaX",
    "X", "X", "cab2N76", "ab2cX", "X",
    "acN78", "X", "c2X", "cacb3X", "cabcbabX",
    "b3c3bc2X", "X", "X", "bN79", "X",
    "aba2ca2b2X", "cB", "X", "cabX", "ab3B",
    "X", "b2ab2B", "caX", "X", "X",
    "baX", "X", "cabX", "aB", "cX",
    "N80", "c2bcabcabacac2acba3bab3a2ca2babaX", "bX", "cab2abX", "X",
    "bca3X", "X", "aX", "N2aX", "B",
    "b2N78", "a2c2abcbX", "X", "X", "X",
    "bX", "caN78", "cbabac2X", "X", "bcX",
    "acB", "aX", "a2b2B", "c2N78", "ba2bB",
    "X", "ac2a2b2ababcba2cb2X", "cbcX", "cac2acX", "aN2bB",
    "X", "aB", "b2caB", "b2X", "cB",
    "N80", "X", "b2a2bX", "cX", "a3bcX",
    "X", "bcbacN75", "a2X", "b2N78", "b2ab2X",
    "B", "bX", "aX", "bcabaB", "X",
    "bac2abcab3a2c3abX", "X", "N80", "abX", "baX",
    "cbabcaN74", "baB", "b2a2c2a2cab2aX", "X", "X",
    "cbacbcb2a2cbc2aB", "X", "aB", "bB", "cbB",
    "caX", "X", "a2babX", "X", "ba2cX",
]


# ---------------------------------------------------------------- medical knowledge (generic)
COND = {
    "HTN": dict(dx="Essential (primary) hypertension", code="I10",
                compl=["headache in the occipital area", "dizziness", "episodes of raised blood pressure up to 160/100 mmHg", "a feeling of heaviness in the head in the morning", "fatigue"],
                hist="Arterial hypertension has been known for about {n} years; blood pressure is monitored at home irregularly.",
                meds=[("Perindopril", "5 mg", "1 tablet in the morning"), ("Amlodipine", "5 mg", "1 tablet in the evening"), ("Indapamide", "1.5 mg", "1 tablet in the morning")],
                recs=["blood pressure measurement twice daily with a diary", "limit table salt to 5 g per day", "follow-up visit in 4 weeks"], bp=True),
    "T2DM": dict(dx="Type 2 diabetes mellitus without complications", code="E11.9",
                 compl=["thirst", "dry mouth", "increased fatigue", "polyuria", "occasional blood glucose swings up to 11 mmol/L"],
                 hist="Type 2 diabetes mellitus was diagnosed {n} years ago; the patient takes glucose-lowering therapy.",
                 meds=[("Metformin", "1000 mg", "1 tablet twice daily after meals"), ("Gliclazide MR", "60 mg", "1 tablet in the morning"), ("Rosuvastatin", "10 mg", "1 tablet in the evening")],
                 recs=["self-monitoring of blood glucose fasting and 2 hours after meals", "diet limiting rapidly absorbed carbohydrates", "ophthalmologist and endocrinologist review once a year"], bp=False),
    "CAD": dict(dx="Stable exertional angina, functional class II", code="I25.1",
                compl=["pressing retrosternal pain on brisk walking", "shortness of breath climbing to the 2nd floor", "palpitations", "a feeling of irregular heartbeat"],
                hist="Ischaemic heart disease for over {n} years; no stenting was performed.",
                meds=[("Bisoprolol", "5 mg", "1 tablet in the morning"), ("Acetylsalicylic acid", "75 mg", "1 tablet after supper"), ("Atorvastatin", "20 mg", "1 tablet in the evening")],
                recs=["avoid significant physical exertion", "sublingual nitroglycerin for an anginal attack", "follow-up ECG in 1 month"], bp=True),
    "URTI": dict(dx="Acute upper respiratory infection, unspecified", code="J06.9",
                 compl=["nasal congestion", "scratchy and sore throat", "dry cough", "fever up to 37.8 °C", "general weakness"],
                 hist="Acute onset {n} days ago, after chilling.",
                 meds=[("Paracetamol", "500 mg", "1 tablet if temperature is above 38.5 °C, no more than 4 times a day"), ("Xylometazoline", "0.1%", "1-2 drops in each nostril up to 3 times a day for no more than 5 days"), ("Ambroxol", "30 mg", "1 tablet three times a day")],
                 recs=["plenty of warm fluids", "bed rest for 3-5 days", "return if the condition worsens or fever lasts more than 3 days"], bp=False),
    "GASTR": dict(dx="Chronic gastritis, unspecified", code="K29.5",
                  compl=["dull epigastric pain after meals", "heartburn", "a feeling of gastric fullness", "morning nausea"],
                  hist="Symptoms have bothered the patient on and off for about {n} years; exacerbations are linked to dietary errors.",
                  meds=[("Omeprazole", "20 mg", "1 capsule 30 minutes before breakfast"), ("Rebamipide", "100 mg", "1 tablet three times a day"), ("Aluminium phosphate", "20 g", "1 sachet for heartburn")],
                  recs=["small meals 5-6 times a day", "avoid spicy and fried food and alcohol", "Helicobacter pylori test"], bp=False),
    "GERD": dict(dx="Gastro-oesophageal reflux disease without oesophagitis", code="K21.9",
                 compl=["heartburn after meals and at night", "acid regurgitation", "a feeling of a lump in the throat"],
                 hist="Heartburn has been present for {n} years and is worse when lying down.",
                 meds=[("Esomeprazole", "20 mg", "1 tablet 30 minutes before meals"), ("Domperidone", "10 mg", "1 tablet three times a day before meals")],
                 recs=["raise the head of the bed", "do not lie down for 3 hours after eating", "review in 8 weeks"], bp=False),
    "BACK": dict(dx="Low back pain", code="M54.5",
                 compl=["lower back pain radiating to the buttock", "restricted movement when bending", "morning stiffness"],
                 hist="The pain began {n} weeks ago after lifting a heavy object; the patient has not seen a doctor before.",
                 meds=[("Meloxicam", "15 mg", "1 tablet daily after meals, 7 days"), ("Tolperisone", "150 mg", "1 tablet twice daily"), ("B vitamins", "complex", "1 tablet daily")],
                 recs=["moderate activity, therapeutic exercises", "avoid lifting heavy objects and chilling", "rehabilitation specialist consultation"], bp=False),
    "KNEE": dict(dx="Gonarthrosis, stage 2", code="M17.1",
                 compl=["knee pain when climbing stairs", "joint crepitus", "stiffness after rest"],
                 hist="Knee pain has been present for over {n} years and is gradually increasing.",
                 meds=[("Diclofenac gel", "1%", "apply to the joint area twice daily"), ("Glucosamine", "1500 mg", "1 sachet daily")],
                 recs=["weight reduction", "low-impact physiotherapy exercises", "follow-up knee X-ray"], bp=False),
    "HYPOT": dict(dx="Hypothyroidism, unspecified", code="E03.9",
                  compl=["low mood", "dry skin", "morning facial swelling", "sensitivity to cold", "weight gain"],
                  hist="Hypothyroidism was found {n} years ago; the patient takes replacement therapy.",
                  meds=[("Levothyroxine", "75 mcg", "1 tablet in the morning on an empty stomach, 30 minutes before food")],
                  recs=["TSH check in 6-8 weeks", "take levothyroxine separately from calcium and iron supplements"], bp=False),
    "ANEM": dict(dx="Iron deficiency anaemia, unspecified", code="D50.9",
                 compl=["weakness", "dizziness", "hair loss", "brittle nails", "shortness of breath on exertion"],
                 hist="Low haemoglobin was found at a routine check-up {n} months ago.",
                 meds=[("Ferrous sulfate", "80 mg", "1 tablet daily between meals"), ("Ascorbic acid", "500 mg", "1 tablet daily")],
                 recs=["repeat complete blood count and ferritin in 4 weeks", "diet with enough animal protein"], bp=False),
    "UTI": dict(dx="Urinary tract infection", code="N39.0",
                compl=["frequent painful urination", "stinging at the end of urination", "dragging lower abdominal pain"],
                hist="Symptoms appeared {n} days ago; body temperature is normal.",
                meds=[("Fosfomycin", "3 g", "1 sachet as a single dose in the evening"), ("Canephron", "50 mg", "2 tablets three times a day")],
                recs=["plenty of fluids", "repeat urinalysis in 7-10 days"], bp=False),
    "ASTH": dict(dx="Mild persistent asthma", code="J45.0",
                 compl=["episodes of nocturnal wheezing", "cough on exertion", "a feeling of breathlessness"],
                 hist="Bronchial asthma was diagnosed {n} years ago; exacerbations are seasonal.",
                 meds=[("Budesonide/formoterol", "160/4.5 mcg", "1 inhalation twice daily"), ("Salbutamol", "100 mcg", "1-2 inhalations as needed")],
                 recs=["rinse the mouth after inhalation", "daily peak flow monitoring", "review in 3 months"], bp=False),
    "SKIN": dict(dx="Atopic dermatitis", code="L20.8",
                 compl=["itching", "rash on flexor surfaces", "dry skin"],
                 hist="The rash has recurred since childhood; the latest exacerbation began {n} weeks ago.",
                 meds=[("Emollient", "cream", "apply 2-3 times daily"), ("Mometasone", "0.1% cream", "1 application daily as a thin layer, up to 7 days"), ("Cetirizine", "10 mg", "1 tablet in the evening")],
                 recs=["avoid contact with allergens", "hypoallergenic diet", "dermatologist review in 2 weeks"], bp=False),
    "MIGR": dict(dx="Migraine without aura", code="G43.0",
                 compl=["throbbing unilateral headache", "nausea during attacks", "photophobia"],
                 hist="Headache attacks 2-3 times a month for {n} years.",
                 meds=[("Sumatriptan", "50 mg", "1 tablet at the onset of an attack, repeat no sooner than after 2 hours"), ("Magnesium citrate", "400 mg", "1 tablet daily")],
                 recs=["headache diary", "regular sleep and meals", "limit caffeine"], bp=False),
}
ADULT = list(COND)
DETAIL_RECS = ["Balanced work and rest schedule, adequate sleep.", "Avoid stressful situations.", "Follow the prescribed therapy without changing doses on your own.",
               "In case of sudden deterioration, seek emergency care immediately.", "Repeat consultation once the test results are available."]
ALLERG = ["No history of allergy.", "Denies drug allergy.", "Reports penicillin intolerance (rash).", "No food allergy reported."]
HABITS = ["Does not smoke, does not abuse alcohol.", "Smokes up to 10 cigarettes a day for many years.", "Drinks alcohol occasionally.", "No bad habits."]
HEREDITY = ["Family history is burdened with cardiovascular disease.", "Family history is not burdened.", "Mother has type 2 diabetes mellitus.", "Father has hypertension."]


# ---------------------------------------------------------------- labs
CBC = [("Hemoglobin", "g/L", None, None, 0), ("Red blood cells", "10^12/L", 3.8, 5.2, 2), ("Hematocrit", "%", 36, 46, 0),
       ("MCV", "fL", 80, 98, 0), ("MCH", "pg", 27, 33, 1), ("Platelets", "10^9/L", 150, 400, 0),
       ("White blood cells", "10^9/L", 4.0, 9.0, 1), ("Neutrophils, segmented", "%", 47, 72, 0), ("Neutrophils, band", "%", 1, 6, 0),
       ("Eosinophils", "%", 0.5, 5, 1), ("Basophils", "%", 0, 1, 1), ("Lymphocytes", "%", 19, 37, 0), ("Monocytes", "%", 3, 11, 0),
       ("ESR", "mm/h", 2, 15, 0)]
BIO = [("Glucose", "mmol/L", 3.9, 5.9, 1), ("Creatinine", "µmol/L", 53, 97, 0), ("Urea", "mmol/L", 2.5, 8.3, 1),
       ("ALT", "U/L", 5, 41, 0), ("AST", "U/L", 5, 40, 0), ("Total bilirubin", "µmol/L", 3.4, 20.5, 1),
       ("Total protein", "g/L", 64, 83, 0), ("C-reactive protein", "mg/L", 0, 5, 1), ("Potassium", "mmol/L", 3.5, 5.1, 1),
       ("Sodium", "mmol/L", 136, 145, 0), ("Uric acid", "µmol/L", 150, 420, 0), ("Ferritin", "µg/L", 15, 150, 0)]
LIPID = [("Total cholesterol", "mmol/L", 3.0, 5.2, 1), ("HDL cholesterol", "mmol/L", 1.0, 2.2, 2), ("LDL cholesterol", "mmol/L", 0.0, 3.0, 2),
         ("Triglycerides", "mmol/L", 0.4, 1.7, 2), ("Atherogenic index", "units", 1.0, 3.0, 1)]
HORM = [("TSH", "mIU/L", 0.4, 4.0, 2), ("Free T4", "pmol/L", 10, 23, 1), ("Glycated hemoglobin HbA1c", "%", 4.0, 6.0, 1),
        ("Vitamin D (25-OH)", "ng/mL", 30, 100, 0)]
URINE = [("Specific gravity", "g/L", 1010, 1025, 0), ("Protein", "g/L", 0, 0.033, 3), ("Glucose", "mmol/L", 0, 0.8, 1),
         ("Leukocytes", "per HPF", 0, 6, 0), ("Erythrocytes", "per HPF", 0, 2, 0), ("Squamous epithelium", "per HPF", 0, 5, 0)]
COAG = [("Prothrombin index", "%", 80, 120, 0), ("INR", "units", 0.8, 1.2, 2), ("APTT", "s", 25, 38, 0), ("Fibrinogen", "g/L", 2.0, 4.0, 1)]
PANELS = {"Complete blood count": CBC, "Blood chemistry panel": BIO, "Lipid profile": LIPID, "Hormones and specific markers": HORM,
          "Urinalysis": URINE, "Coagulation panel": COAG}


def fmt(v, dec):
    return f"{v:.{dec}f}" if dec else str(int(round(v)))


def lab_table(rng, ctx, title, rows=None, with_flags=True):
    rows = rows or PANELS[title]
    out = [f"**{title}**", "", "| Test | Result | Units | Reference range | Flag |", "|---|---|---|---|---|"]
    for name, unit, lo, hi, dec in rows:
        if name == "Hemoglobin":
            lo, hi = (132, 164) if not ctx.pat["f"] else (118, 148)
        if hi == 0 and lo == 0:
            continue
        span = hi - lo
        r = rng.random()
        if r < 0.72:
            v, flag = lo + span * rng.uniform(0.1, 0.9), ""
        elif r < 0.86:
            v, flag = hi + span * rng.uniform(0.03, 0.4), "↑"
        else:
            v, flag = lo - span * rng.uniform(0.03, 0.3), "↓"
        if v < 0:
            v, flag = lo + span * 0.1, ""
        ref = f"{fmt(lo, dec)} - {fmt(hi, dec)}"
        out.append(f"| {name} | {fmt(v, dec)} | {unit} | {ref} | {flag} |")
    return "\n".join(out)


# ---------------------------------------------------------------- instrumental
def us_abdomen(rng):
    return ("Abdominal ultrasound. Liver: right lobe " + f"{rng.randint(115, 140)} mm, smooth contours, echogenicity " +
            rng.choice(["unchanged", "diffusely increased", "moderately increased"]) + ", homogeneous structure. Gallbladder: " +
            rng.choice(["no stones, walls not thickened", "walls thickened, no stones", "a single stone up to 6 mm"]) +
            f". Common bile duct {rng.randint(3, 6)} mm. Pancreas: " + rng.choice(["normal size, homogeneous echo structure", "increased echogenicity, clear contours"]) +
            ". Spleen not enlarged. Kidneys: normal size, pelvicalyceal system not dilated. No free fluid in the abdominal cavity.\n"
            "Conclusion: " + rng.choice(["sonographic signs of fatty infiltration of the liver", "no sonographic signs of pathology", "sonographic signs of chronic cholecystitis"]) + ".")


def us_thyroid(rng):
    return (f"Thyroid ultrasound. Right lobe {rng.randint(35, 50)} x {rng.randint(11, 17)} x {rng.randint(12, 18)} mm, left lobe "
            f"{rng.randint(35, 50)} x {rng.randint(11, 17)} x {rng.randint(12, 18)} mm, isthmus {rng.randint(2, 5)} mm. Volume {fmt(rng.uniform(7, 18), 1)} cm3. Echogenicity " +
            rng.choice(["average", "reduced", "moderately reduced"]) + ", structure " + rng.choice(["homogeneous", "finely granular", "focally heterogeneous"]) +
            ". Regional lymph nodes not enlarged.\nConclusion: " + rng.choice(["sonographic picture within age norms", "diffuse thyroid changes", "nodule of the right lobe, TI-RADS 2"]) + ".")


def ecg(rng):
    hr = rng.randint(54, 98)
    return (f"12-lead ECG. Rhythm " + rng.choice(["sinus", "sinus", "sinus arrhythmia"]) + f", heart rate {hr} bpm. Cardiac axis " +
            rng.choice(["normal", "deviated to the left", "horizontal"]) + f". PQ {rng.randint(130, 200)} ms, QRS {rng.randint(80, 110)} ms, QT {rng.randint(340, 430)} ms. " +
            rng.choice(["No signs of myocardial ischaemia.", "Nonspecific ST-T changes in leads V4-V6.", "Occasional supraventricular extrasystoles.", "Signs of left ventricular hypertrophy."]) +
            "\nConclusion: " + rng.choice(["ECG without acute pathology", "moderate diffuse myocardial changes", "repolarisation abnormalities"]) + ".")


def xray(rng):
    return ("Chest X-ray, frontal view. Lung fields " + rng.choice(["clear, no focal or infiltrative shadows", "without fresh focal changes, lung markings increased in the lower zones", "with infiltration in the right lower lobe"]) +
            ". Lung roots structured. Costophrenic angles free. Cardiac shadow " + rng.choice(["not enlarged", "moderately enlarged to the left"]) + ", aorta unremarkable.\n"
            "Conclusion: " + rng.choice(["no pathology detected", "signs of chronic bronchitis", "radiographic signs of pneumonia, follow-up recommended"]) + ".")


def echo(rng):
    return (f"Echocardiography. Aorta {rng.randint(28, 36)} mm, left atrium {rng.randint(33, 44)} mm, LV end-diastolic dimension {rng.randint(44, 56)} mm, end-systolic dimension {rng.randint(28, 38)} mm, "
            f"interventricular septum thickness {rng.randint(8, 13)} mm, LVEF {rng.randint(52, 66)}%. " +
            rng.choice(["Valves without significant changes.", "Mitral regurgitation grade 1.", "Aortic valve leaflet sclerosis without stenosis."]) +
            " Pericardium unremarkable.\nConclusion: " + rng.choice(["Left ventricular contractile function is preserved", "Moderate left ventricular wall hypertrophy, type 1 diastolic dysfunction"]) + ".")


INSTR = [us_abdomen, us_thyroid, ecg, xray, echo]
INSTR_TITLE = {us_abdomen: "Ultrasound examination", us_thyroid: "Ultrasound examination", ecg: "Electrocardiography",
               xray: "X-ray examination", echo: "Echocardiography"}


# ---------------------------------------------------------------- context
class Ctx:
    def __init__(self, rng, pat, date, masks, docno, mis):
        self.rng, self.pat, self.date, self.masks = rng, pat, date, set(masks)
        self.idx = {}
        self.docno, self.mis = docno, mis
        self.age = (date - pat["dob"]).days // 365

    def ph(self, kind, key="main"):
        d = self.idx.setdefault(kind, {})
        if key not in d:
            d[key] = len(d) + 1
        return f"[{kind}_{d[key]}]"

    def has(self, kind):
        return kind in self.masks

    def g(self, m, f):
        return f if self.pat["f"] else m

    def D(self, d=None):
        return (d or self.date).strftime("%d.%m.%Y")


def age_word(n):
    return f"{n} year" + ("" if n == 1 else "s")


def id_lines(ctx, compact=False):
    """Identification lines for every masked kind + open demographics."""
    rng, L = ctx.rng, []
    p = ctx.pat
    dob = ctx.D(p["dob"])
    if ctx.has("PATIENT"):
        L.append(rng.choice(["Patient: {}", "Patient name: {}", "Patient (full name): {}"]).format(ctx.ph('PATIENT')))
        L.append(f"Date of birth: {dob}" if rng.random() < 0.85 else f"Age: {age_word(ctx.age)}")
    else:
        L.append(f"Sex: {ctx.g('male', 'female')}, date of birth: {dob}" if rng.random() < 0.8 else f"{ctx.g('Male', 'Female')}, {age_word(ctx.age)}")
    def pick(kind, opts):
        fmt_, key = rng.choice(opts)
        L.append(fmt_.format(ctx.ph(kind, key)))

    if ctx.has("NUMBER"):
        pick("NUMBER", [("Policy number: {}", "polis"), ("Insurance policy number: {}", "polis"), ("Patient card number: {}", "card"),
                        ("Passport: {}", "pass"), ("Contract number: {}", "contract")])
        if rng.random() < 0.18:
            L.append(f"Tax ID: {ctx.ph('NUMBER', 'tin')}")
    if ctx.has("PERSON"):
        # private non-staff persons only: staff names are open by policy, so a masked staff name would make an
        # invalid canary (a policy-following judge must NOT flag it).
        pick("PERSON", [("Accompanying person: {}", "priv"), ("Legal representative of the patient: {}", "priv"),
                        ("Payer of services: {}", "priv"), ("Trusted person of the patient: {}", "priv")])
    if ctx.has("ADDRESS"):
        pick("ADDRESS", [("Home address: {}", "main"), ("Place of residence: {}", "main"), ("Registration address: {}", "main")])
    if ctx.has("PHONE"):
        pick("PHONE", [("Contact phone: {}", "main"), ("Patient phone: {}", "main")])
    if ctx.has("EMAIL"):
        pick("EMAIL", [("E-mail: {}", "main"), ("E-mail for sending results: {}", "main")])
    if ctx.has("RELATIVE"):
        rel = ctx.rng.choice(["mother", "father", "wife", "husband", "daughter", "son"]) if ctx.age > 17 else ctx.rng.choice(["mother", "father"])
        if ctx.age > 17 and rel in ("wife", "husband"):
            rel = "husband" if ctx.pat["f"] else "wife"
        L.append(rng.choice(["Contact person ({0}): {1}", "Information provided by the patient's {0}: {1}"]).format(rel, ctx.ph('RELATIVE')))
    return L


def head(ctx, title, compact=False, full=False):
    rng = ctx.rng
    L = [CLINIC]
    if full:
        L.append(f"{CLINIC_ADDR}, tel. {CLINIC_TEL}")
    num = f"MIS No. {ctx.mis}" if rng.random() < 0.7 else f"Document number {ctx.docno}"
    L.append(f"**{title}** {num} dated {ctx.D()}" if not compact else f"{title} {num} dated {ctx.D()}")
    return L


def signature(ctx, spec=None):
    rng = ctx.rng
    sp = spec or rng.choice(SPEC)
    return f"\n{sp} {doc_name(rng)}"


# ---------------------------------------------------------------- body pieces
def vitals(ctx, bp=False):
    rng = ctx.rng
    sys_ = rng.randint(135, 168) if bp else rng.randint(105, 132)
    dia = rng.randint(85, 100) if bp else rng.randint(65, 84)
    return f"BP {sys_}/{dia} mmHg, heart rate {rng.randint(58, 96)} bpm, SpO2 {rng.randint(94, 99)}%, body temperature 36.{rng.randint(4, 9)} °C"


def objective(ctx, bp=False, long=False):
    rng = ctx.rng
    s = (f"Condition {rng.choice(['satisfactory', 'relatively satisfactory', 'of moderate severity'])}. Alert and oriented. Skin {rng.choice(['of normal colour, clear', 'pale, clear', 'moist, of normal colour'])}. "
         f"{vitals(ctx, bp)}. Breathing {rng.choice(['vesicular, no wheezes', 'harsh, occasional dry wheezes'])}. Heart sounds {rng.choice(['rhythmic, clear', 'muffled, rhythmic'])}. "
         f"Abdomen {rng.choice(['soft, non-tender on palpation', 'soft, moderately tender in the epigastrium'])}. Liver not palpable below the costal margin. "
         f"Oedema {rng.choice(['absent', 'moderate on the lower legs'])}. Pasternatsky sign negative bilaterally.")
    if long:
        s += f" Height {rng.randint(155, 190)} cm, body weight {rng.randint(52, 105)} kg. Peripheral lymph nodes not enlarged. No meningeal signs. No focal neurological symptoms."
    return s


def meds_table(rng, conds, n=None):
    rows = []
    for c in conds:
        rows += COND[c]["meds"]
    rng.shuffle(rows)
    rows = rows[: n or len(rows)]
    out = ["| No. | Drug | Dose | Instructions | Duration |", "|---|---|---|---|---|"]
    for i, (a, b, c) in enumerate(rows, 1):
        out.append(f"| {i} | {a} | {b} | {c} | {rng.choice(['14 days', '1 month', '3 months', 'ongoing', '7 days'])} |")
    return "\n".join(out)


def followup(ctx):
    rng = ctx.rng
    c = COND[rng.choice(ctx.pat["conds"])]
    d = ctx.date - dt.timedelta(days=rng.randint(10, 400))
    return (f"Examination {ctx.D(d)}. Complaints: {rng.choice(c['compl'])}, {rng.choice(['decreased', 'unchanged', 'worsened'])}. {vitals(ctx, c['bp'])}. "
            f"Diagnosis: {c['dx']} ({c['code']}). {rng.choice(['Therapy continued.', 'Drug dose adjusted.', 'Additional investigation ordered.'])} {rng.choice(DETAIL_RECS)}")


def diary_day(ctx, d, c):
    rng = ctx.rng
    return (f"{ctx.D(d)}. Condition {rng.choice(['satisfactory', 'stable', 'of moderate severity', 'with positive dynamics'])}. Complaints: {rng.choice(c['compl'])}, {rng.choice(['minor', 'decreased', 'moderate'])}. "
            f"{vitals(ctx, c['bp'])}. {rng.choice(['Clear lung sound on percussion.', 'Vesicular breathing.', 'Heart sounds rhythmic.'])} "
            f"{rng.choice(['Treatment as planned.', 'Infusion therapy continued.', 'No therapy adjustment needed.', 'A drug was added as indicated.'])}")


def lab_extra(ctx):
    rng = ctx.rng
    t = rng.choice(list(PANELS))
    return f"Laboratory test results dated {ctx.D(ctx.date - dt.timedelta(days=rng.randint(0, 20)))}\n\n" + lab_table(rng, ctx, t)


def instr_extra(ctx):
    rng = ctx.rng
    f = rng.choice(INSTR)
    return f"Instrumental investigation data dated {ctx.D(ctx.date - dt.timedelta(days=rng.randint(0, 30)))}. " + f(rng)


def extra_block(ctx, kind):
    rng = ctx.rng
    w = {"consult": [(followup, 4), (lab_extra, 3), (instr_extra, 3)],
         "discharge": [(lambda c: diary_day(c, c.date - dt.timedelta(days=rng.randint(1, 20)), COND[rng.choice(c.pat["conds"])]), 6), (lab_extra, 3), (instr_extra, 2)],
         "lab": [(lab_extra, 1)], "instr": [(instr_extra, 1)],
         "rx": [(lambda c: "Additional instructions: " + " ".join(rng.sample(DETAIL_RECS, 3)), 1)],
         "short": [(lambda c: rng.choice(SHORT_FILL), 1)]}[kind]
    fns, ws = zip(*w)
    return rng.choices(fns, ws)[0](ctx)


SHORT_FILL = ["Issued for presentation on request.", "Valid for 30 days.", "Stamp of the medical centre.", "The certificate is issued without stating the diagnosis.",
              "The patient may return if needed.", "Valid upon presentation of an identity document.", "A follow-up visit is recommended.",
              "Recorded from the patient's own account.", "A copy is kept in the medical records.", "The result must be assessed by a physician.",
              "The physician advised the patient to follow the recommendations.", "No emergency care required.", "Consultation provided under the contract."]


def cap(r):
    return r[0].upper() + r[1:]


# ---------------------------------------------------------------- document builders
def b_consult(ctx, target):
    rng = ctx.rng
    cs = ctx.pat["conds"]
    c = COND[cs[0]]
    L = head(ctx, "Physician Consultation (Outpatient Visit)", full=target > 900) + id_lines(ctx)
    L += ["", "**Complaints:** " + ((f"The patient {ctx.ph('PATIENT')} complains of " if ctx.has("PATIENT") else "The patient complains of ") if rng.random() < .6 else "Complaints of ") + ", ".join(rng.sample(c["compl"], min(3, len(c["compl"])))) + "."]
    L += ["", "**History of present illness:** " + c["hist"].format(n=rng.randint(2, 15)) + f" Treatment has been {rng.choice(['irregular', 'regular', 'episodic'])}."]
    if target > 1200:
        L += ["**Past medical history:** " + " ".join([rng.choice(ALLERG), rng.choice(HABITS), rng.choice(HEREDITY)]) +
              (" Comorbidities: " + "; ".join(COND[x]["dx"] for x in cs[1:]) + "." if len(cs) > 1 else "")]
    L += ["", "**Objective findings:** " + objective(ctx, c["bp"], target > 2200)]
    L += ["", f"**Diagnosis:** {c['dx']} ({c['code']})." + (f" Comorbid: {COND[cs[1]]['dx']} ({COND[cs[1]]['code']})." if len(cs) > 1 and target > 1200 else "")]
    if target > 1000:
        L += ["", "**Investigation plan:** " + rng.choice(["complete blood count, blood chemistry panel, ECG", "urinalysis, abdominal ultrasound", "lipid profile, fasting blood glucose, ECG"]) + "."]
    L += ["", "**Recommendations:**"] + [f"{i}. {cap(r)}." for i, r in enumerate(c["recs"], 1)]
    if target > 800:
        L += ["", "**Prescriptions:**", meds_table(rng, cs[:2])]
    return L, "consult"


def b_lab(ctx, target):
    rng = ctx.rng
    L = head(ctx, "Laboratory Test Results", full=target > 900) + id_lines(ctx)
    L += ["", f"Sample collection date: {ctx.D(ctx.date - dt.timedelta(days=rng.randint(0, 2)))}", ""]
    L.append(lab_table(rng, ctx, "Complete blood count" if rng.random() < 0.6 else "Blood chemistry panel"))
    return L, "lab"


def b_instr(ctx, target):
    rng = ctx.rng
    f = rng.choice(INSTR)
    L = head(ctx, f"Report: {INSTR_TITLE[f].lower()}", full=target > 900) + id_lines(ctx)
    L += ["", f(rng)]
    return L, "instr"


def b_discharge(ctx, target):
    rng = ctx.rng
    cs = ctx.pat["conds"]
    c = COND[cs[0]]
    n = rng.randint(5, 14)
    adm = ctx.date - dt.timedelta(days=n)
    L = head(ctx, "Discharge Summary (Day-Care Unit)", full=True) + id_lines(ctx)
    L += ["", f"Admission date: {ctx.D(adm)}. Discharge date: {ctx.D()}. Length of treatment: {n} days.",
          "", f"**Diagnosis at discharge:** {c['dx']} ({c['code']})." + (" Comorbid: " + "; ".join(f"{COND[x]['dx']} ({COND[x]['code']})" for x in cs[1:]) + "." if len(cs) > 1 else ""),
          "", f"**Complaints on admission:** " + ", ".join(rng.sample(c["compl"], min(3, len(c["compl"])))) + ".",
          "", "**History:** " + c["hist"].format(n=rng.randint(2, 15)) + " " + rng.choice(ALLERG) + " " + rng.choice(HEREDITY),
          "", "**Condition on admission:** " + objective(ctx, c["bp"], True),
          "", "**Treatment given:**", meds_table(rng, cs),
          "", "**Course:** " + rng.choice(["The patient's condition improved with treatment.", "Positive dynamics, complaints resolved.", "Condition stabilised, treatment well tolerated."]),
          "", "**Condition at discharge:** " + rng.choice(["satisfactory", "stable"]) + ". " + vitals(ctx, c["bp"]) + ".",
          "", "**Recommendations after discharge:**"] + [f"{i}. {cap(r)}." for i, r in enumerate(c["recs"] + rng.sample(DETAIL_RECS, 2), 1)]
    return L, "discharge"


def b_rx(ctx, target):
    rng = ctx.rng
    cs = ctx.pat["conds"]
    L = head(ctx, "Medication Treatment Plan / Prescription Sheet", full=target > 900) + id_lines(ctx)
    L += ["", f"Diagnosis: {COND[cs[0]]['dx']} ({COND[cs[0]]['code']})", "", meds_table(rng, cs[:2])]
    return L, "rx"


def b_online(ctx, target):
    rng = ctx.rng
    c = COND[rng.choice(ctx.pat["conds"])]
    L = head(ctx, "Online Consultation", compact=target < 460) + id_lines(ctx)
    L += [f"Complaints: {rng.choice(c['compl'])}, {rng.choice(c['compl'])}.", f"Recommendations: {rng.choice(c['recs'])}; {rng.choice(c['recs'])}.",
          "Format: video call, in-person examination if needed."]
    return L, "short"


def b_cert(ctx, target):
    rng = ctx.rng
    c = COND[rng.choice(ctx.pat["conds"])]
    cmp_ = target < 460
    L = head(ctx, "Medical Certificate", compact=True) + id_lines(ctx)
    L += [rng.choice([f"Consulted a physician regarding: {c['dx']} ({c['code']}).", f"Examined at the medical centre, diagnosis: {c['code']}.",
                      f"Received outpatient treatment. Diagnosis: {c['code']}."])]
    return L, "short"


def b_referral(ctx, target):
    rng = ctx.rng
    c = COND[rng.choice(ctx.pat["conds"])]
    L = head(ctx, "Referral", compact=target < 460) + id_lines(ctx)
    L += [f"Purpose: specialist consultation ({rng.choice(SPEC).lower()}).", f"Diagnosis: {c['dx']} ({c['code']}).", f"Justification: {rng.choice(c['compl'])}."]
    return L, "short"


BUILDERS = {"consult": b_consult, "lab": b_lab, "instr": b_instr, "discharge": b_discharge, "rx": b_rx, "online": b_online,
            "cert": b_cert, "referral": b_referral}


def pick_type(rng, t):
    if t < 460:
        return rng.choices(["cert", "referral", "online", "instr", "rx"], [4, 3, 3, 1, 1])[0]
    if t < 1500:
        return rng.choices(["online", "rx", "instr", "lab", "referral", "consult", "cert"], [2, 2, 3, 3, 1, 2, 1])[0]
    if t < 3600:
        return rng.choices(["consult", "lab", "discharge", "instr", "rx"], [5, 3, 3, 1, 1])[0]
    return rng.choices(["discharge", "consult", "lab"], [5, 3, 2])[0]


def _unrle(s):
    out = []
    for m in re.finditer(r"([a-cNXB])(\d*)", s):
        out.append(m.group(1) * int(m.group(2) or 1))
    return "".join(out).translate(str.maketrans("abc", "012"))


def build_doc(rng, pat, date, masks, target, docno, mis, trace):
    ctx = Ctx(rng, pat, date, masks, docno, mis)
    btype = pick_type(rng, target)
    if target < 460 and btype in ("instr", "rx"):
        btype = "cert"
    head_lines, kind = BUILDERS[btype](ctx, target)
    if target < 460:
        head_lines = [x for x in head_lines if x != ""]
    sig = signature(ctx)
    body = "\n".join(head_lines)
    # Fill-up loop: the Ukrainian generator adds extra blocks greedily by text length; here the decisions are
    # replayed from the recorded trace so that the sequence of random draws stays identical.
    # token: B = stop before drawing; 0/1/2 = draw 3 candidates and append that one; X = draw, then stop; N = draw, append nothing
    blocks = []
    for tok in trace:
        if tok == "B":
            break
        cands = [extra_block(ctx, kind) for _ in range(3)]
        if tok in "012":
            blocks.append(cands[int(tok)])
        elif tok == "X":
            break
    text = body
    for b in blocks:
        text += ("\n" if kind == "short" else "\n\n") + b
    text += "\n" + sig
    return text, btype


# ---------------------------------------------------------------- cohort
QUANT = [(0.0, 234), (0.10, 241), (0.25, 443), (0.5, 1704), (0.75, 2375), (0.90, 3556), (0.95, 5473), (0.99, 9915), (0.995, 10300), (1.0, 27600)]


def qfun(u):
    for (u0, v0), (u1, v1) in zip(QUANT, QUANT[1:]):
        if u <= u1:
            return v0 + (v1 - v0) * (u - u0) / (u1 - u0)
    return QUANT[-1][1]


def make(rng):
    pats = []
    for i in range(N_PAT):
        f = rng.random() < 0.55
        child = rng.random() < 0.1
        year = rng.randint(2012, 2018) if child else rng.randint(1942, 2003)
        conds = ["URTI", "SKIN"] if child else rng.sample(ADULT, rng.randint(1, 3))
        if child:
            conds = rng.sample(conds, 2)
        pats.append(dict(id=900001 + i, f=f, dob=dt.date(year, rng.randint(1, 12), rng.randint(1, 28)), conds=conds))
    # patient per doc, targets by stratified quantiles
    pat_of = [rng.randrange(N_PAT) for _ in range(N_DOCS)]
    us = [(i + 0.5) / N_DOCS for i in range(N_DOCS)]
    rng.shuffle(us)
    targets = [qfun(u) for u in us]
    masked = set(rng.sample(range(N_DOCS), 124))  # ~62%
    # per-doc mask sets
    plan = {}
    for i in sorted(masked):
        m = [k for k, p in (("PATIENT", 0.88), ("PERSON", 0.82), ("NUMBER", 0.78)) if rng.random() < p]
        if not m:
            m = [rng.choice(["PATIENT", "PERSON", "NUMBER"])]
        plan[i] = set(m)
    big = [i for i in sorted(masked) if targets[i] >= 700]
    for kind, n in (("ADDRESS", 4), ("PHONE", 3), ("RELATIVE", 3), ("EMAIL", 3)):
        for i in rng.sample(big, n):
            plan[i].add(kind)
    # order docs by patient then date
    order = sorted(range(N_DOCS), key=lambda i: (pat_of[i], i))
    docs = []
    for new_pos, i in enumerate(order):
        pat = pats[pat_of[i]]
        date = dt.date(2024, 1, 10) + dt.timedelta(days=rng.randint(0, 1050))
        text, btype = build_doc(rng, pat, date, plan.get(i, set()), targets[i], rng.randint(10000, 99999), rng.randint(1000000, 9999999),
                                _unrle(FILL_TRACE[new_pos]))
        docs.append(dict(patient_id=pat["id"], document_id=9000001 + new_pos, text=text, _t=btype))
    return docs


# ---------------------------------------------------------------- self-check
REAL_MOB = re.compile(r"\+?380\s?(50|63|66|67|68|73|91|92|93|94|95|96|97|98|99)")
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+")
PH = re.compile(r"\[(PATIENT|PERSON|RELATIVE|NUMBER|ADDRESS|PHONE|EMAIL)_(\d+)\]")
CYR = re.compile("[\u0400-\u04FF]")


def self_check(docs):
    for d in docs:
        t = d["text"]
        assert not REAL_MOB.search(t), "real mobile prefix"
        assert not CYR.search(t), "Cyrillic in output"
        for e in EMAIL.findall(t):
            assert e.endswith("example.com") or e.endswith("example.org"), e
        for s in COMMON50:
            assert s not in t, s
        for ph in re.findall(r"\[[^\]]*\]", t):
            assert PH.fullmatch(ph), ph
    assert len({d["document_id"] for d in docs}) == len(docs)
    assert len(docs) == N_DOCS and len({d["patient_id"] for d in docs}) <= N_PAT


def stats(docs):
    L = sorted(len(d["text"]) for d in docs)
    q = lambda p: L[min(len(L) - 1, int(p * len(L)))]
    print("docs:", len(docs), "patients:", len({d["patient_id"] for d in docs}), "total chars:", sum(L))
    print("length: min", L[0], "p10", q(.1), "p25", q(.25), "p50", q(.5), "p75", q(.75), "p90", q(.9), "p95", q(.95), "p99", q(.99), "max", L[-1])
    print("share > 6000 chars: %.1f%%" % (100 * sum(x > 6000 for x in L) / len(L)))
    occ, dd = Counter(), Counter()
    for d in docs:
        ks = [m.group(1) for m in PH.finditer(d["text"])]
        occ.update(ks)
        dd.update(set(ks))
    print("mask occurrences:", dict(occ))
    print("docs containing type:", dict(dd))
    print("docs with >=1 mask: %d (%.0f%%)" % (sum(bool(PH.search(d["text"])) for d in docs), 100 * sum(bool(PH.search(d["text"])) for d in docs) / len(docs)))
    print("doc types:", dict(Counter(d["_t"] for d in docs)))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rng = random.Random(SEED)
    docs = make(rng)
    self_check(docs)
    with open(sys.argv[1], "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
            for d in docs:
                gz.write((json.dumps({k: d[k] for k in ("patient_id", "document_id", "text")}, ensure_ascii=False) + "\n").encode("utf-8"))
    stats(docs)


if __name__ == "__main__":
    main()
