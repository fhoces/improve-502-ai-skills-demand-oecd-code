# Code for Figure 1, written from the paper

The study is "Six questions about the demand for artificial intelligence skills in labour markets" (Manca, OECD Social, Employment and
Migration Working Papers No. 286, 2023). The code goes from Lightcast (Burning Glass) US job postings and their skill keywords to the
standardized relevance of "Artificial Intelligence" for every occupation and the top 20 of Figure 1. **It has never been run on the author's
data. It has no result.** What was done and checked: [the report](../IMPROVEMENT-REPORT.md).

## The chain
1. `code/chain.py`, `read_postings`: the postings of the year, one per job identifier, each with its occupation (printed page 22).
2. `read_skills`: the skill keywords of each kept posting, all kinds pooled, each keyword once per posting and one token (page 23).
3. `documents` and `train`: one Doc2Vec model in its PV-DBOW form, each posting a document tagged with its occupation, with skip-gram skill
   vectors trained in the same space (Box 2 and the Appendix, pages 22 and 54).
4. `relevance`: the cosine of the "Artificial Intelligence" vector and each occupation vector (the Appendix formula), standardized to mean 0
   and standard deviation 1 across occupations (note of Figure 1), ranked.
5. `code/run_all.py`: runs all and writes `relevance_all.tsv`, `figure1_top20.tsv`, `run_counts.tsv` and `vectors.npz`.

`code/settings.json` holds every setting; `out/choices.tsv` gives each one its place in the paper. One worker thread and a fixed seed make a
run repeat exactly; with more threads it does not.

## How to run it on the postings

    python3 code/run_all.py <folder with Main_YYYY-MM.txt and Skills_YYYY-MM.txt> [<output folder>]

## The tests, on made-up postings

    python3 test/run_tests.py out/checks.txt

The made-up postings are written into a temporary folder and are not kept in the repository. Their occupations, skills and numbers are
invented and say nothing about the study.
