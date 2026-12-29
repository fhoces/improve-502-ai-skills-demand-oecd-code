"""One command for the whole chain: python3 code/run_all.py <inputs folder> [<output folder>] [<settings file>]

From Lightcast (Burning Glass) US job postings and their skills to the standardized relevance of "Artificial
Intelligence" for every occupation and the top 20 (Figure 1 of Manca, 2023). The inputs folder holds the vendor's
monthly files Main_YYYY-MM.txt and Skills_YYYY-MM.txt (tab-separated). Writes relevance_all.tsv, figure1_top20.tsv and
run_counts.tsv in the output folder."""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python3 code/run_all.py <inputs folder> [<output folder>] [<settings file>]")
    # a guard: older gensim versions seed vectors through Python's hash (gensim 4.3 does not); fix it all the same
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    sys.path.insert(0, HERE)
    import chain

    inputs = sys.argv[1]
    if not os.path.isdir(inputs):
        sys.exit(f"STOP: missing input: the inputs folder ({inputs})")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "out")
    st = json.load(open(chain.need(sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "settings.json"),
                                   "the settings file")))
    os.makedirs(out, exist_ok=True)

    posts, c1 = chain.read_postings(inputs, st)
    skills, c2 = chain.read_skills(inputs, st, posts)
    docs, n_post = chain.documents(posts, skills, st)
    model = chain.train(docs, st, max(len(v) for v in skills.values()))
    names = {o: n for o, n in posts.values()}
    rows = chain.relevance(model, st, names, n_post)

    cols = ["rank", "occupation", "name", "postings", "cosine", "relevance_std"]
    for fname, part in (("relevance_all.tsv", rows), ("figure1_top20.tsv", rows[: st["top_n"]])):
        with open(os.path.join(out, fname), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
            w.writeheader()
            for r in part:
                w.writerow({k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k]) for k in cols})
    import numpy as np
    occs = list(model.dv.index_to_key)
    np.savez(os.path.join(out, "vectors.npz"), keyword=model.wv[st["ai_keyword"]], occupations=np.array(occs),
             occupation_vectors=np.array([model.dv[o] for o in occs]))
    counts = {**c1, **c2, "documents": len(docs), "occupations": len(rows), "vocabulary": len(model.wv)}
    with open(os.path.join(out, "run_counts.tsv"), "w") as f:
        f.write("count\tvalue\n" + "".join(f"{k}\t{v}\n" for k, v in counts.items()))
    top = rows[0]
    print(f"top occupation: {top['name']} ({top['occupation']}), standardized relevance {top['relevance_std']:.3f}; "
          f"{len(rows)} occupations, {c1['postings_kept']} postings")


if __name__ == "__main__":
    main()
