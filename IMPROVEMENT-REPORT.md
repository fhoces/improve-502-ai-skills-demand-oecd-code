# Improvement report: which occupations AI skills are most relevant to

| | |
|---|---|
| Study | Six questions about the demand for artificial intelligence skills in labour markets |
| Authors | Fabio Manca, 2023 (OECD Social, Employment and Migration Working Papers No. 286) |
| Version used | The OECD working paper of February 2023, https://doi.org/10.1787/ac1bebf0-en |
| Census score before | 3 of 7: method described in detail; no code or data published |
| Census score after | 4 of 7: code written from the paper, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 28 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 5.32 dollars at API list prices: 2.36 for the searches, the code and its checks and 2.96 for the second check and this repository |

## 1. Summary
The author published no code and no data, and the job postings behind the paper are sold under licence. This repository adds Python code, written from the paper, that goes from the postings and their skill keywords to the standardized relevance of the keyword "Artificial Intelligence" for every occupation and the top 20 occupations of Figure 1 (United States, 2019; the top bar, Computer Scientist, is about 4.4 on the chart). It has been tested on made-up postings only, so the published figure is not computed.

## 2. What the authors published
The paper only. Searched on 28 December 2026: GitHub repositories (four queries on the title, the "semantic skill bundle matrix" and the author with the topic), GitHub code (the phrase "Semantic Skill Bundle"), the DataCite index of data deposits, and Crossref by title. None returned code, data or a later version of the paper. An earlier search by the census project (November 2026) found nothing on the OECD page, Zenodo, OSF or Harvard Dataverse.

## 3. What was improved
`improved/code/` holds the chain of Figure 1 (Box 2, printed pages 22 to 24, and the Appendix, printed page 54), in five steps. First, the postings of 2019 are read from the vendor's monthly files, one per job identifier, each with its occupation. Second, the skill keywords of each posting are read, all kinds pooled (knowledge areas, tools, abilities, page 23), each keyword one token. Third, one Doc2Vec model in its PV-DBOW form is trained on the postings, each posting a document tagged with its occupation, with skip-gram word vectors trained in the same space; this gives a vector for each skill and each occupation. Fourth, the relevance of "Artificial Intelligence" to an occupation is the cosine of the two vectors (the Appendix formula). Fifth, the cosines are standardized to mean 0 and standard deviation 1 across occupations and the top 20 are kept.

No pre-trained language model is used: the paper says its vectors were trained on the postings only (footnote 9, page 22). No list of AI skills is needed: Figure 1 rests on the one keyword "Artificial Intelligence".

`improved/code/settings.json` holds every choice the paper leaves open. `improved/test/` writes made-up postings in the vendor's file layout and checks the code against computations written apart from it.

## 4. How it was checked
All on made-up postings (`improved/out/checks.txt`):
- the counts of postings kept, of other years, of blank occupations, of repeated job identifiers, of postings with skills and of skill keywords kept agree with a count written apart in plain Python;
- the cosines and standardized values agree with a numpy computation from the saved vectors (largest gaps 4e-7 and 1e-6);
- the standardized values have mean 0 and standard deviation 1 over all occupations, and every cosine lies between -1 and 1;
- the made-up files plant an order of AI affinity across 40 occupations: the rank correlation between the computed relevance and the planted affinity is 0.875 (the test asks for at least 0.8). The planted top occupation comes first with the default seed. This is reported, not tested: neighbouring occupations differ little in planted affinity, and with training seeds 2 to 5 the planted top came first once and second to fifth otherwise (rank correlations 0.82 to 0.88);
- six planted errors are caught: the wrong year, a join of skills to postings on the wrong identifier, SOC codes in place of the vendor's occupations, standardization over the top 20 only, a dot product in place of the cosine, and a filter that drops the baseline keywords;
- six alternative settings run (one document per occupation, a window of 5, SOC codes, larger vectors and more passes, and two other sets for the standardization);
- the code stops with a clear message when an input is missing, and a run from a clean copy gives identical files.

The first made-up files had only 84 distinct skills, where real postings carry thousands. On them the planted top occupation came sixth. The made-up files were then given about 1,400 skills with very unequal frequencies; the code and its settings were not changed. The second check rebuilt files with 84 skills from the same generator: the rank correlation with the planted affinity was then close to zero, and about -0.9 with the down-sampling of frequent words turned off. So the method, not only the code, recovers the planted order only when the AI keyword is one among many skills. Why it fails with few skills was not established. Real postings have thousands of keywords, and "Artificial Intelligence" is a rare one.

A second check by a new agent wrote its own version of the chain from the paper and the frozen note before reading this code. Run on the same made-up files with the same order of documents, it gives the same cosines to six decimals. It found three faults, now fixed, and a wrong explanation of the 84-skill result (corrected above). The default output did not change (top value 1.752 before and after). The test that the planted top comes first passed with the default seed only, so it is now reported and not tested. The reading "one document per occupation" would have kept only the first 10,000 keywords of each occupation, because the gensim library reads no more of a document; on the made-up files no occupation is that long, so its result did not change. Two other readings of the standardization were missing from the switches. It also added a count of the keywords kept and a sixth planted error. With more than one worker thread the training does not repeat exactly; one worker is the default.

## 5. What it does not do
It does not compute Figure 1 or any number of the paper. It has never run on the Lightcast postings. The made-up numbers in `improved/out/checks.txt` mean nothing about AI. Word2Vec and Doc2Vec results depend on training settings the paper does not print, so even with the postings the order of nearby occupations may differ from the figure. It does not cover the other countries (Figures 2 to 4), the skills that go with AI (Question 2), the diffusion index (Question 3) or the wage results (Questions 4 to 6).

## 6. Choices the paper does not state
Listed in `improved/out/choices.tsv` and in `improved/code/settings.json`. The ones that matter most:
- the occupation: the text says postings are mapped to 6-digit SOC codes (page 22), but the labels of Figure 1 ("Computer Scientist", "Data / Data Mining Analyst", "Researcher / Research Associate") are the vendor's own occupation titles. Default: the vendor's occupation code; SOC is a switch;
- one model or two: the paper names Word2Vec for skills and Doc2Vec for occupations. A cosine between a skill and an occupation needs both in one space, so the default trains them together in one PV-DBOW model;
- the document: one per posting, tagged with its occupation (alternative: one per occupation);
- the window: the whole posting, because the context of a skill is "the other skills mentioned in the job posting" (page 54) and their order means nothing (alternative: 5);
- the training settings (vector size 100, 10 passes, words seen fewer than 5 times dropped, down-sampling 0.001): not printed; the defaults of the gensim library;
- standardization over all occupations: the 20 plotted bars all lie between about 2.2 and 4.4, which standardizing only the 20 plotted values could not give. The note of Figure 1 does not say over which set. Two other readings are switches: over every skill with every occupation (same order, other values), and for each occupation over all skills (the order can change);
- the training seed and the number of worker threads: one thread and a fixed seed give the same numbers on every run. With the made-up files the first occupation changes with the seed, so the order of close occupations in Figure 1 may depend on it too.

## 7. How to get the data
The repository holds no data.
- Lightcast (formerly Burning Glass) US online job postings of 2019 and their skill keywords, in monthly main and skills files: sold by Lightcast under licence. Not obtained.
- The paper: a public PDF (address in `improved/inputs/SOURCES.tsv`). Read for the method only; the code does not read it.

## 8. How to run it
Python 3.11 with gensim 4.3, numpy and scipy. From the folder `improved/`: put the monthly files `Main_YYYY-MM.txt` and `Skills_YYYY-MM.txt` in one folder, set the column names of your files in `code/settings.json`, then:
- `python3 code/run_all.py <inputs folder> [<output folder>]` writes `relevance_all.tsv` (every occupation), `figure1_top20.tsv`, `run_counts.tsv` and `vectors.npz`;
- `python3 test/run_tests.py [<checks file>]` writes `out/checks.txt`. It makes its own made-up postings in a temporary folder. It takes under a minute.
- `python3 test/make_fake.py <folder> <truth file>` writes one set of made-up postings, on which `code/run_all.py` can be tried.

## 9. Files
Nothing of the author is included; the paper is at https://doi.org/10.1787/ac1bebf0-en. `IMPROVEMENT-REPORT.md`: this report. `improved/README.md`: what each file does and how to run it. `improved/code/`: `chain.py` (the five steps), `run_all.py` (one command), `settings.json` (every switch; its place in the paper is in `out/choices.tsv`). `improved/test/`: `make_fake.py` (made-up postings in the vendor's layout, with a planted order of AI affinity; seed 502 gives the same files every time) and `run_tests.py` (checks, alternative readings and planted errors). `improved/out/`: `checks.txt` (every check and planted error, on made-up postings) and `choices.tsv` (every choice with its place in the paper). `improved/inputs/SOURCES.tsv`: the inputs and who holds them. The made-up files are not stored: the tests write them again in a temporary folder.
