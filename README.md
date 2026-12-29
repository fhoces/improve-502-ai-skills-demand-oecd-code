# Improvement of "Six questions about the demand for artificial intelligence skills in labour markets" (Manca)

OECD Social, Employment and Migration Working Papers No. 286, February 2023.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, that goes from online job postings and their skill keywords to the standardized relevance of the keyword "Artificial
Intelligence" for every occupation and the top 20 occupations of Figure 1 (United States, 2019). **It holds code and no result.** The postings
are sold under licence, so the code has been run only on made-up postings, and no number was compared with the paper. **It has never run on
the author's data.** Everything is in `improved/`. It holds none of the author's materials and no data.

## Where to get the original materials

- **The paper**: https://doi.org/10.1787/ac1bebf0-en. No code and no data of the author were found for it. Section 2 of the report lists the
  places searched.
- **The job postings** (Lightcast, formerly Burning Glass Technologies: US online job postings of 2019 with their occupation and skill
  keywords, in monthly main and skills files): sold by Lightcast under licence, https://lightcast.io/.

## Running

Python 3.11 with gensim 4.3, numpy and scipy. From `improved/`:

    python3 test/make_fake.py test/fake test/fake_truth.tsv     # one set of made-up postings (seed 502)
    python3 code/run_all.py test/fake test/fake_out             # the chain on it
    python3 test/run_tests.py out/checks.txt                    # every check and six planted errors, under a minute

A holder of the postings runs `python3 code/run_all.py <folder with Main_YYYY-MM.txt and Skills_YYYY-MM.txt> [<output folder>]` after setting
the column names of the files in `code/settings.json`. See `improved/README.md`.
