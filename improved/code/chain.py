"""The chain of Figure 1 of Manca (2023), "Six questions about the demand for artificial intelligence skills in labour
markets", OECD Social, Employment and Migration Working Paper 286: from US online job postings and their skill keywords
(Lightcast, formerly Burning Glass) to the standardized relevance of the keyword "Artificial Intelligence" for every
occupation, and the top 20 occupations.

Steps (pages are the paper's printed pages):
 1. postings of the year, one per job identifier, with an occupation (page 22; Figure 1 title)
 2. skill keywords of each posting, all categories pooled, one token per keyword (page 23; Table 1, page 55)
 3. Word2Vec skill vectors and Doc2Vec PV-DBOW occupation vectors, trained on the postings only (Box 2, pages 22-23;
    Appendix, page 54)
 4. cosine similarity of the keyword vector and each occupation vector (Appendix formula, page 54)
 5. standardized to mean 0 and standard deviation 1 (note of Figure 1, page 24); top 20 plotted
Every choice the paper leaves open is a switch in settings.json."""
import csv
import glob
import os
import sys

import numpy as np


def need(path, what):
    if not os.path.exists(path):
        sys.exit(f"STOP: missing input: {what} ({path})")
    return path


def _files(inputs, pattern, what):
    found = sorted(glob.glob(os.path.join(inputs, pattern)))
    if not found:
        sys.exit(f"STOP: missing input: {what} (no file matches {pattern} in {inputs})")
    return found


def _rows(path, sep):
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f, delimiter=sep)


def _year(value):
    # JobDate as the vendor writes it: YYYY-MM-DD
    try:
        return int(str(value)[:4])
    except ValueError:
        return None


def read_postings(inputs, st):
    """Step 1. Returns {job id: (occupation code, occupation name)} and counts of what was dropped."""
    blank = set(st["blank_values"])
    key, occ, occn = st["main_key"], st["occupation_column"], st["occupation_name_column"]
    posts, counts = {}, {"main_rows": 0, "other_year": 0, "blank_occupation": 0, "duplicate_job_id": 0}
    for path in _files(inputs, st["main_glob"], "main postings files"):
        for r in _rows(path, st["sep"]):
            counts["main_rows"] += 1
            if _year(r[st["date_column"]]) != st["year"]:
                counts["other_year"] += 1
                continue
            if r[occ] in blank:
                counts["blank_occupation"] += 1
                continue
            jid = r[key]
            if jid in posts:
                counts["duplicate_job_id"] += 1
                if st["dedupe_job_id"]:
                    continue
                jid = f"{jid}#dup{counts['duplicate_job_id']}"
            posts[jid] = (r[occ], r.get(occn, r[occ]))
    counts["postings_kept"] = len(posts)
    return posts, counts


def read_skills(inputs, st, posts):
    """Step 2. Returns {job id: [skill tokens]} for the kept postings, each skill once per posting, in file order."""
    blank = set(st["blank_values"])
    key, sk = st["skills_key"], st["skill_column"]
    filt = st.get("skill_category_filter")
    skills, counts = {}, {"skill_rows": 0, "skill_rows_unmatched": 0, "skill_repeats_in_posting": 0}
    seen = {}
    for path in _files(inputs, st["skills_glob"], "skills files"):
        for r in _rows(path, st["sep"]):
            counts["skill_rows"] += 1
            jid = r[key]
            if jid not in posts:
                counts["skill_rows_unmatched"] += 1
                continue
            s = r[sk]
            if s in blank:
                continue
            if filt and r.get(filt["column"]) not in filt["keep"]:
                continue
            got = seen.setdefault(jid, set())
            if s in got:
                counts["skill_repeats_in_posting"] += 1
                continue
            got.add(s)
            skills.setdefault(jid, []).append(s)
    counts["postings_with_skills"] = len(skills)
    counts["skill_tokens_kept"] = sum(len(v) for v in skills.values())
    return skills, counts


def documents(posts, skills, st):
    """Documents for Doc2Vec: one per posting (tag = occupation), or one per occupation."""
    from gensim.models.doc2vec import TaggedDocument
    n_post = {}
    for jid in skills:
        n_post[posts[jid][0]] = n_post.get(posts[jid][0], 0) + 1
    keep_occ = {o for o, n in n_post.items() if n >= st["min_postings_per_occupation"]}
    if st["doc_unit"] == "posting":
        docs = [TaggedDocument(skills[j], [posts[j][0]]) for j in sorted(skills) if posts[j][0] in keep_occ]
    elif st["doc_unit"] == "occupation":
        by = {}
        for j in sorted(skills):
            if posts[j][0] in keep_occ:
                by.setdefault(posts[j][0], []).extend(skills[j])
        # gensim reads at most 10,000 tokens of a document and drops the rest without a word: a long occupation is
        # cut into pieces of 10,000 tokens that share its tag (all its postings then count, as in one document)
        docs = [TaggedDocument(v[i:i + 10000], [o]) for o, v in sorted(by.items()) for i in range(0, len(v), 10000)]
    else:
        sys.exit(f"STOP: unknown doc_unit {st['doc_unit']}")
    return docs, n_post


def train(docs, st, longest_posting):
    """Step 3. One PV-DBOW model; with dbow_words=1 the skill vectors are trained by skip-gram in the same space."""
    from gensim.models.doc2vec import Doc2Vec
    if st["window"] == "posting":  # the whole posting is the context of a skill (Appendix, page 54)
        window = longest_posting
    else:
        window = int(st["window"])
    return Doc2Vec(documents=docs, dm=st["dm"], dbow_words=st["dbow_words"], window=window,
                   vector_size=st["vector_size"], epochs=st["epochs"], min_count=st["min_count"],
                   negative=st["negative"], sample=st["sample"], alpha=st["alpha"], seed=st["seed"],
                   workers=st["workers"])


def similarity(a, b, kind):
    """Step 4. The Appendix formula: (A . B) / (|A| |B|)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if kind == "cosine":
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    if kind == "dot":  # kept only as a planted error
        return float(a @ b)
    sys.exit(f"STOP: unknown similarity {kind}")


def relevance(model, st, names, n_post):
    """Steps 4 and 5. Rows: occupation, name, postings, cosine, standardized value, rank."""
    kw = st["ai_keyword"]
    if kw not in model.wv.key_to_index:
        sys.exit(f"STOP: the keyword {kw!r} is not in the vocabulary (fewer than min_count={st['min_count']} postings?)")
    v = model.wv[kw]
    occs = list(model.dv.index_to_key)
    cos = np.array([similarity(v, model.dv[o], st["similarity"]) for o in occs])
    order = np.argsort(-cos, kind="stable")
    if st["standardize_over"] in ("all", "top_n"):
        base = cos if st["standardize_over"] == "all" else cos[order[: st["top_n"]]]  # top_n: kept only as a planted error
        z = (cos - base.mean()) / base.std(ddof=st["sd_ddof"])
    elif st["standardize_over"] in ("matrix", "within_occupation"):
        # alternatives of the note of Figure 1: the cosines of every skill with every occupation (the whole SSBM), or
        # each occupation's cosines with every skill (this one can change the order of occupations)
        W = model.wv.vectors / np.linalg.norm(model.wv.vectors, axis=1, keepdims=True)
        D = np.array([model.dv[o] for o in occs], dtype=float)
        M = (D / np.linalg.norm(D, axis=1, keepdims=True)) @ W.T
        if st["standardize_over"] == "matrix":
            z = (cos - M.mean()) / M.std(ddof=st["sd_ddof"])
        else:
            z = (cos - M.mean(axis=1)) / M.std(axis=1, ddof=st["sd_ddof"])
        order = np.argsort(-z, kind="stable")
    else:
        sys.exit(f"STOP: unknown standardize_over {st['standardize_over']}")
    rows = []
    for rank, i in enumerate(order, start=1):
        o = occs[i]
        rows.append({"rank": rank, "occupation": o, "name": names.get(o, o), "postings": n_post.get(o, 0),
                     "cosine": float(cos[i]), "relevance_std": float(z[i])})
    return rows
