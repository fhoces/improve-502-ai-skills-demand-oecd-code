"""Made-up Lightcast (Burning Glass) US postings in the vendor's layout, for tests only. Never real data.

usage: python3 test/make_fake.py <inputs folder to write> <truth file to write> [seed]

Layout: monthly tab-separated files Main_YYYY-MM.txt (one row per posting, blanks written "na") and Skills_YYYY-MM.txt
(one row per posting and skill). Two identifiers in the main file: BGTJobId (the key of the skills file) and JobID
(the source's own id, from the same number range, so a join on the wrong one runs silently).
Planted structure: 40 vendor occupations (BGTOcc) in 14 SOC codes, each SOC mixing occupations of high and low AI
affinity. In 2019 the share of a posting's skills drawn from the AI cluster rises with the occupation's planted affinity;
in 2018 the order of affinity is reversed (a wrong year then reverses the ranking). About 1 percent of main rows repeat
a job id, about 3 percent have a blank occupation, and a few skill rows repeat within a posting."""
import csv
import os
import random
import sys

MAIN_COLS = ["BGTJobId", "JobID", "JobDate", "CleanTitle", "CanonTitle", "SOC", "SOCName", "ONET", "ONETName",
             "BGTOcc", "BGTOccName", "Edu", "MaxEdu", "Degree", "Exp", "MinSalary", "MaxSalary", "PayFrequency",
             "Employer", "Sector", "SectorName", "NAICS3", "City", "State", "BestFitMSA", "Internship"]
SKILL_COLS = ["BGTJobId", "JobDate", "Skill", "SkillCluster", "SkillClusterFamily", "IsSoftware", "IsSpecialized",
              "IsBaseline"]

AI_CLUSTER = ["Artificial Intelligence", "Machine Learning", "Deep Learning", "Natural Language Processing",
              "TensorFlow", "Computer Vision", "Neural Networks", "Python", "Data Science", "PyTorch",
              "Predictive Models", "Big Data"]
CLUSTERS = {
    "Machine Learning": AI_CLUSTER,
    "Software Development": ["Java", "JavaScript", "SQL", "Git", "C++", "Software Engineering", "Agile Development",
                             "Linux", "Debugging", "Web Development", "APIs", "Unit Testing"],
    "Finance": ["Accounting", "Budgeting", "Financial Reporting", "Auditing", "Accounts Payable", "Payroll",
                "General Ledger", "Tax Preparation", "Forecasting", "Reconciliation"],
    "Health Care": ["Patient Care", "Nursing", "Medical Coding", "Vital Signs", "CPR", "Medication Administration",
                    "Electronic Medical Records", "Phlebotomy", "Infection Control", "Triage"],
    "Sales and Marketing": ["Sales", "Marketing", "Customer Relationship Management", "Lead Generation",
                            "Market Research", "Social Media", "Product Management", "Negotiation", "Branding",
                            "Search Engine Optimization"],
    "Manufacturing": ["Machining", "Welding", "Quality Control", "Forklift Operation", "Lean Manufacturing",
                      "AutoCAD", "Blueprint Reading", "Preventive Maintenance", "Assembly", "Six Sigma"],
    "Logistics": ["Inventory Management", "Shipping", "Warehousing", "Supply Chain", "Scheduling",
                  "Freight", "Procurement", "Order Fulfillment", "Logistics Planning", "Routing"],
    "Baseline": ["Communication Skills", "Teamwork / Collaboration", "Problem Solving", "Microsoft Excel",
                 "Organizational Skills", "Detail-Oriented", "Writing", "Planning", "Customer Service",
                 "Time Management"],
}
OTHER = [c for c in CLUSTERS if c not in ("Machine Learning", "Baseline")]
# real postings carry thousands of distinct keywords with very unequal frequencies: pad each cluster with made-up
# keywords and draw with Zipf weights (rank r has weight 1/r), named keywords first
for _c, _v in CLUSTERS.items():
    _v.extend(f"{_c} keyword {j:03d}" for j in range(1, (60 if _c == "Machine Learning" else 200) + 1))
ZIPF = {c: [1.0 / r for r in range(1, len(v) + 1)] for c, v in CLUSTERS.items()}
N_OCC, N_SOC = 40, 14


def occupations(rng):
    occ = []
    for i in range(N_OCC):
        aff = round(0.02 + 0.55 * (N_OCC - 1 - i) / (N_OCC - 1), 4)  # planted 2019 affinity, occupation 01 highest
        soc_i = i % N_SOC  # each SOC mixes high and low affinity occupations
        occ.append({"BGTOcc": f"{11 + soc_i % 8}-{1000 + 10 * soc_i}.{90 + i // N_SOC:02d}",
                    "BGTOccName": f"Made-up occupation {i + 1:02d}",
                    "SOC": f"{11 + soc_i % 8}-{1000 + 10 * soc_i}", "SOCName": f"Made-up SOC group {soc_i + 1:02d}",
                    "aff2019": aff, "home": OTHER[i % len(OTHER)]})
    rev = [o["aff2019"] for o in occ][::-1]
    for o, a in zip(occ, rev):
        o["aff2018"] = a
    return occ


def skill_cluster(s):
    for c, v in CLUSTERS.items():
        if s in v:
            return c


def draw_skills(rng, o, year):
    aff = o[f"aff{year}"]
    n = rng.randint(4, 14)
    out = []
    for _ in range(n):
        u = rng.random()
        if u < aff:
            out.append(rng.choices(AI_CLUSTER, ZIPF["Machine Learning"])[0])
        elif u < aff + (1 - aff) * 0.55:
            out.append(rng.choices(CLUSTERS[o["home"]], ZIPF[o["home"]])[0])
        elif u < aff + (1 - aff) * 0.75:
            c = rng.choice(OTHER)
            out.append(rng.choices(CLUSTERS[c], ZIPF[c])[0])
        else:
            out.append(rng.choices(CLUSTERS["Baseline"], ZIPF["Baseline"])[0])
    return list(dict.fromkeys(out))  # the vendor lists a keyword once per posting


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: python3 test/make_fake.py <inputs folder> <truth file> [seed]")
    folder, truth = sys.argv[1], sys.argv[2]
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 502)
    os.makedirs(folder, exist_ok=True)
    occ = occupations(rng)
    weights = [rng.uniform(0.5, 2.0) for _ in occ]  # unequal group sizes
    months = [(2018, m, 1400) for m in (10, 11, 12)] + [(2019, m, 750) for m in range(1, 13)]
    ids = rng.sample(range(10 ** 8, 10 ** 9), 25000)
    src_ids = ids[:]
    rng.shuffle(src_ids)  # JobID: same range, another order
    k = 0
    for year, month, n in months:
        tag = f"{year}-{month:02d}"
        with open(os.path.join(folder, f"Main_{tag}.txt"), "w", newline="") as fm, \
                open(os.path.join(folder, f"Skills_{tag}.txt"), "w", newline="") as fs:
            wm = csv.writer(fm, delimiter="\t", lineterminator="\n")
            ws = csv.writer(fs, delimiter="\t", lineterminator="\n")
            wm.writerow(MAIN_COLS)
            ws.writerow(SKILL_COLS)
            last = None
            for _ in range(n):
                o = rng.choices(occ, weights)[0]
                jid, sid = ids[k], src_ids[k]
                k += 1
                date = f"{year}-{month:02d}-{rng.randint(1, 28):02d}"
                blank = rng.random() < 0.03
                sal = rng.random() < 0.3
                lo = rng.randint(30, 150) * 1000
                row = [jid, sid, date, "na", "na", o["SOC"], o["SOCName"], f"{o['SOC']}.00", "na",
                       "na" if blank else o["BGTOcc"], "na" if blank else o["BGTOccName"],
                       rng.choice(["12", "14", "16", "18", "na"]), "na", rng.choice(["Bachelor's", "na"]),
                       rng.choice(["1", "2", "3", "5", "na"]), lo if sal else "na",
                       lo + 10000 if sal else "na", "na", rng.choice(["na", "Made-up employer"]),
                       rng.choice(["51", "54", "62", "na"]), "na", rng.choice(["511", "541", "622", "na"]),
                       "na", rng.choice(["CA", "NY", "TX", "WA", "MA"]), "na", "0"]
                wm.writerow(row)
                if last is not None and rng.random() < 0.01:
                    wm.writerow(last)  # a repeated job id
                last = row
                sk = draw_skills(rng, o, year)
                if rng.random() < 0.02:
                    sk.append(sk[0])  # a skill row repeated within a posting
                for s in sk:
                    c = skill_cluster(s)
                    ws.writerow([jid, date, s, c, "Information Technology" if c in ("Machine Learning",
                                 "Software Development") else "na", 1 if s in ("Python", "TensorFlow", "PyTorch",
                                 "Java", "SQL", "Microsoft Excel", "AutoCAD") else 0,
                                 0 if c == "Baseline" else 1, 1 if c == "Baseline" else 0])
    with open(truth, "w") as f:
        f.write("BGTOcc\tSOC\taff2019\taff2018\n")
        for o in occ:
            f.write(f"{o['BGTOcc']}\t{o['SOC']}\t{o['aff2019']}\t{o['aff2018']}\n")
    print(f"made-up files written: {folder}; planted truth: {truth}")


if __name__ == "__main__":
    main()
