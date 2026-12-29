"""Tests on made-up postings: independent computations against the code, a recovery check of the planted structure,
alternative switches, planted errors that must fail, a repeat run and a clear stop.
usage: python3 test/run_tests.py [<checks file to write>]"""
import copy
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")
RUN = os.path.join(CODE, "run_all.py")
BASE = json.load(open(os.path.join(CODE, "settings.json")))
sys.path.insert(0, CODE)
from chain import similarity  # noqa: E402


def tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def run(inputs, out, st):
    os.makedirs(out, exist_ok=True)
    sfile = os.path.join(out, "settings.json")
    json.dump(st, open(sfile, "w"))
    p = subprocess.run([sys.executable, RUN, inputs, out, sfile], capture_output=True, text=True)
    return p


def independent_counts(inputs, st):
    """Steps 1 and 2 in plain Python, written apart from chain.py."""
    blank = {"", "na", "NA"}
    ids, dup, other, blk = set(), 0, 0, 0
    for path in sorted(glob.glob(os.path.join(inputs, "Main_*.txt"))):
        for r in csv.DictReader(open(path, newline=""), delimiter="\t"):
            if not r["JobDate"].startswith(str(st["year"])):
                other += 1
            elif r["BGTOcc"] in blank:
                blk += 1
            elif r["BGTJobId"] in ids:
                dup += 1
            else:
                ids.add(r["BGTJobId"])
    pairs = set()
    for path in sorted(glob.glob(os.path.join(inputs, "Skills_*.txt"))):
        for r in csv.DictReader(open(path, newline=""), delimiter="\t"):
            if r["BGTJobId"] in ids and r["Skill"] not in blank:
                pairs.add((r["BGTJobId"], r["Skill"]))
    return {"other_year": other, "blank_occupation": blk, "duplicate_job_id": dup, "postings_kept": len(ids),
            "postings_with_skills": len({j for j, _ in pairs}), "skill_tokens_kept": len(pairs)}


def checks_on(out, truth, inputs, st):
    """Every check on one output folder. Returns a list of (name, pair, passed)."""
    res = []
    rows = tsv(os.path.join(out, "relevance_all.tsv"))
    cnt = {r["count"]: int(r["value"]) for r in tsv(os.path.join(out, "run_counts.tsv"))}
    ind = independent_counts(inputs, BASE)
    for k, v in ind.items():
        res.append((f"count {k}: code vs independent", f"{cnt.get(k)} vs {v}", cnt.get(k) == v))
    # steps 4 and 5 again from the saved vectors, with numpy only
    vz = np.load(os.path.join(out, "vectors.npz"))
    kw, occ, V = vz["keyword"], list(vz["occupations"]), vz["occupation_vectors"]
    cos = V @ kw / (np.linalg.norm(V, axis=1) * np.linalg.norm(kw))
    z = (cos - cos.mean()) / cos.std()
    mine = dict(zip(occ, zip(cos, z)))
    dc = max(abs(float(r["cosine"]) - mine[r["occupation"]][0]) for r in rows)
    dz = max(abs(float(r["relevance_std"]) - mine[r["occupation"]][1]) for r in rows)
    res.append(("cosine: code vs independent numpy, largest gap", f"{dc:.2e} vs tolerance 1e-5", dc < 1e-5))
    res.append(("standardized value: code vs independent, largest gap", f"{dz:.2e} vs tolerance 1e-5", dz < 1e-5))
    zs = np.array([float(r["relevance_std"]) for r in rows])
    res.append(("standardized values over all occupations: mean, sd", f"{zs.mean():.4f}, {zs.std():.4f} vs 0, 1",
                abs(zs.mean()) < 1e-4 and abs(zs.std() - 1) < 1e-4))
    cs = np.array([float(r["cosine"]) for r in rows])
    res.append(("cosines within [-1, 1]", f"{cs.min():.3f} to {cs.max():.3f}", bool((abs(cs) <= 1 + 1e-9).all())))
    res.append(("ranks follow the standardized value", "descending", bool((np.diff(zs) <= 1e-12).all())))
    # recovery of the planted structure (2019 affinity, vendor occupation codes)
    t = {r["BGTOcc"]: float(r["aff2019"]) for r in tsv(truth)}
    top_true = max(t, key=t.get)
    # reported, not a test: the planted affinities of neighbouring occupations differ by 0.014, so the first place
    # changes with the training seed (planted top first at seeds 1 and 4, second to fifth at seeds 2, 3 and 5)
    rk = [r["occupation"] for r in rows].index(top_true) + 1 if top_true in [r["occupation"] for r in rows] else None
    res.append(("planted top occupation: its rank (reported, no pass or fail)", f"rank {rk}; first {rows[0]['occupation']}",
                None))
    common = [r for r in rows if r["occupation"] in t]
    rho = spearmanr([t[r["occupation"]] for r in common], [float(r["cosine"]) for r in common])[0] if len(common) > 2 else float("nan")
    res.append(("Spearman of relevance and planted affinity, all occupations", f"{rho:.3f} vs at least 0.8",
                bool(rho >= 0.8)))
    return res


def main():
    out_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "out", "checks.txt")
    tmp = tempfile.mkdtemp(prefix="t502_")
    inputs, truth = os.path.join(tmp, "fake"), os.path.join(tmp, "truth.tsv")
    subprocess.run([sys.executable, os.path.join(HERE, "make_fake.py"), inputs, truth], check=True, capture_output=True)
    lines, ok = [], True

    def put(s):
        lines.append(s)
        print(s)

    put("Checks on made-up postings (test/make_fake.py, seed 502). Never real data.")
    put("== Default settings")
    p = run(inputs, os.path.join(tmp, "default"), BASE)
    put(f"run: {p.stdout.strip() or p.stderr.strip()[-300:]}")
    for name, pair, passed in checks_on(os.path.join(tmp, "default"), truth, inputs, BASE):
        put(f"{'REPORT' if passed is None else 'PASSED' if passed else 'FAILED'}\t{name}\t{pair}")
        ok &= passed is None or bool(passed)
    sim_ok = abs(similarity([2, 0, 1], [1, 3, 0], "cosine") - similarity([4, 0, 2], [1, 3, 0], "cosine")) < 1e-12
    put(f"{'PASSED' if sim_ok else 'FAILED'}\tsimilarity unchanged when a vector is doubled\t(vectors of unequal length)")
    ok &= sim_ok

    put("== Repeat run in a new folder: identical files")
    run(inputs, os.path.join(tmp, "repeat"), BASE)
    same = all(open(os.path.join(tmp, "default", f)).read() == open(os.path.join(tmp, "repeat", f)).read()
               for f in ("relevance_all.tsv", "figure1_top20.tsv", "run_counts.tsv"))
    put(f"{'PASSED' if same else 'FAILED'}\trepeat run gives identical output files\t3 files")
    ok &= same

    put("== Alternative readings (must run; results reported, no target)")
    for name, change in (("doc_unit occupation", {"doc_unit": "occupation"}), ("window 5", {"window": 5}),
                         ("occupation_column SOC", {"occupation_column": "SOC", "occupation_name_column": "SOCName"}),
                         ("vector_size 300, epochs 20", {"vector_size": 300, "epochs": 20}),
                         ("standardize_over within_occupation", {"standardize_over": "within_occupation"}),
                         ("standardize_over matrix", {"standardize_over": "matrix"})):
        st = {**copy.deepcopy(BASE), **change}
        o = os.path.join(tmp, "alt_" + name.replace(" ", "_").replace(",", ""))
        p = run(inputs, o, st)
        if p.returncode:
            put(f"FAILED\talternative {name} runs\t{p.stderr.strip()[-200:]}")
            ok = False
            continue
        rows = tsv(os.path.join(o, "relevance_all.tsv"))
        t = {r["BGTOcc"]: float(r["aff2019"]) for r in tsv(truth)}
        if change.get("occupation_column") == "SOC":
            put(f"RAN\talternative {name}\ttop {rows[0]['occupation']} at {float(rows[0]['relevance_std']):.3f}; "
                f"{len(rows)} groups (each made-up SOC mixes high and low affinity)")
        else:
            rho = spearmanr([t[r["occupation"]] for r in rows], [float(r["relevance_std"]) for r in rows])[0]
            put(f"RAN\talternative {name}\ttop {rows[0]['occupation']} at {float(rows[0]['relevance_std']):.3f}; "
                f"Spearman with planted affinity {rho:.3f}")

    put("== Planted errors (each must make at least one check fail)")
    planted = (("wrong year (2018)", {"year": 2018}),
               ("wrong merge key (main file JobID)", {"main_key": "JobID"}),
               ("wrong occupation key (SOC)", {"occupation_column": "SOC", "occupation_name_column": "SOCName"}),
               ("standardized over the top 20 only", {"standardize_over": "top_n"}),
               ("dot product, not cosine", {"similarity": "dot"}),
               ("baseline keywords dropped (a wrong filter)", {"skill_category_filter": {"column": "IsBaseline", "keep": ["0"]}}))
    for name, change in planted:
        st = {**copy.deepcopy(BASE), **change}
        o = os.path.join(tmp, "err_" + list(change)[0])
        p = run(inputs, o, st)
        if p.returncode:
            caught, why = True, "the run stopped: " + p.stderr.strip().replace(tmp, "<temp>")[-120:]
        else:
            failed = [n for n, _, passed in checks_on(o, truth, inputs, BASE) if passed is not None and not passed]
            caught, why = bool(failed), "; ".join(failed) or "no check failed"
        put(f"{'CAUGHT' if caught else 'MISSED'}\t{name}\t{why}")
        ok &= caught

    put("== An occupation longer than 10,000 tokens is kept whole (gensim reads 10,000 tokens of a document)")
    from chain import documents  # noqa: E402
    big = {f"j{i}": ("occ", "occ") for i in range(2500)}
    sk = {j: [f"s{k}" for k in range(10)] for j in big}
    docs, _ = documents(big, sk, {**BASE, "doc_unit": "occupation"})
    n = sum(len(d.words) for d in docs)
    long_ok = n == 25000 and max(len(d.words) for d in docs) <= 10000
    put(f"{'PASSED' if long_ok else 'FAILED'}\tdoc_unit occupation keeps every token in pieces of 10,000\t{n} tokens in {len(docs)} pieces vs 25000")
    ok &= long_ok

    put("== Clear stop when an input is missing")
    empty = os.path.join(tmp, "empty")
    os.makedirs(empty)
    p = run(empty, os.path.join(tmp, "stop"), BASE)
    stop = p.returncode != 0 and "STOP: missing input" in p.stderr
    msg = p.stderr.strip().replace(empty, "<empty folder>")
    put(f"{'PASSED' if stop else 'FAILED'}\tempty inputs folder stops with a clear message\t{msg[-90:]}")
    ok &= stop

    put(f"== ALL {'PASSED' if ok else 'NOT PASSED'}")
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    open(out_file, "w").write("\n".join(lines) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
