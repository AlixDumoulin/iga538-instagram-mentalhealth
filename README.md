# The Meta Inference Gap: How mental-health ads reach a user without health targeting

IGA 538 Technology, Privacy & the Transnational Nature of the Internet, Harvard Kennedy School. Final project by Alix Dumoulin and Célia Pellet.

For the full Meta data explorer, see this repo: https://github.com/AlixDumoulin/meta-data-explorer. It will allow you to upload your own data (on your own machine) and understand what Meta knows and infers about you.

This folder holds the code behind every number and figure in the paper. It has two scripts:

| Script | What it does |
|---|---|
| `01_parse_and_describe.py` | Reads the Instagram and Facebook data exports, writes tidy tables, and describes the dataset (record counts and date ranges per source). |
| `02_analysis.py` | Runs the full analysis and draws Figures 1–9. Every reported number is written to `results.json`. |

## Running the code

Run from the repository folder, in this order. The paper uses the exports downloaded on October 30, 2026.

```
python3 appendix/01_parse_and_describe.py --instagram exports/<instagram folder> --facebook exports/<facebook folder>
python3 appendix/02_analysis.py              # full run
python3 appendix/02_analysis.py --skip-llm   # reuse saved language-model scores
```

The full run takes several minutes, mostly to load and query the local language model. Model outputs are cached in `analysis_out/appendix/cache/`, so later runs are faster.

**Requirements:** Python 3.10 or later. Install the packages with `pip install -r requirements.txt` (the versions used for the paper; Python 3.13). Figures use the Aptos font where it is installed, and fall back to Helvetica or Arial otherwise.

## Inputs (not included in this repository)

**Data exports.** Put them in `exports/`. They are not shared because they contain personal data.
- An Instagram export in JSON format. Ads, viewed content, likes, saves, follows, searches, websites visited, targeting categories and advertiser lists are read from it.
- A Facebook export in HTML format. Only the "Ads interests" page is read from it.

**Hand-coded files.** Put them in `manual/`. They are not shared because they describe the ads and interests on one person's account. To run the code on another export, create them in this format:

| File | Columns | Content |
|---|---|---|
| `advertiser_coding.csv` | `advertiser, impressions, suggested_topic, topic` | Topic of each advertiser seen: `mental health`, `comparison (skiing/outdoor)`, `other health` or `neutral`. `topic` (hand-coded) overrides `suggested_topic`. |
| `mh_ads_review.csv` (optional) | `url, include` | Hand review of individual ads: `include` = yes or no overrides the rule |
| `mh_advertisers.csv` | `advertiser, type` | Kind of each mental-health advertiser: `mental-health service`, `clinical-trial recruiter`, `career direction` or `publisher` |
| `interest_buckets.csv` | `interest, bucket` | Grouping of the interests, used only to colour Figure 3 |

The topic lexicon, with explicit and proxy terms per topic, is included: `explorer/lexicon.json`.

## What each part of `02_analysis.py` does

| Section | Question | Method | Output |
|---|---|---|---|
| A. Coding the ads | Which ads are about mental health, and which about skiing? | An ad counts as mental health if its advertiser is coded mental health, or its text contains an explicit mental-health term. A skiing ad is defined the same way. | — |
| B. H1, explicit targeting | Does Meta list mental health among Alix's categories or interests? | Lexicon match on the 33 categories and 574 interests | Figures 1, 2 |
| C. H2, proxies and inference | Are listed interests close to mental health, and can a model infer the interest from them? | Cosine similarity of text embeddings (BAAI/bge-small-en-v1.5). An open language model (Qwen2.5-3B-Instruct) is asked whether a profile suggests each of 16 topics. | Figures 3, 4 |
| D. Custom audiences | Do mental-health advertisers hold a list that includes Alix? | Exact name match against "advertisers using your activity or information", plus a one-sided Fisher exact test | Figure 5 |
| E. H3, bursts | Did mental-health ads arrive as a steady share or in a burst? | Daily shares, plus a permutation test on advertisers' first appearance (50,000 relabellings). A robustness check reshuffles labels only among advertisers with a similar number of ads. | Figures 6, 7, 8 |
| F. Trigger | Does Alix's recent activity predict a mental-health ad? | Activity labelled with a zero-shot classifier (facebook/bart-large-mnli). Logistic regression with leave-one-day-out cross-validation, a permutation p-value and SHAP values. It is fitted with and without timing signals. | Figure 9 |

## Outputs

Everything is written to `analysis_out/appendix/`:

| Path | Content |
|---|---|
| `data/*.parquet` | Tidy tables: ads, activity, categories, interests, advertiser lists |
| `tables/dataset_description.csv` | Record counts and date ranges per source |
| `tables/results.json` | Every number reported in the paper |
| `tables/llm_profile_scores.csv` | Language-model scores per profile and topic |
| `figures/Fig1…Fig9` | Figures as PNG (3200 × 1800) and SVG |

## Notes

- **Privacy.** Everything runs locally. Models are open weights downloaded from Hugging Face, and no data is sent to any outside service. Message folders are never opened. Scripts print counts and date ranges only. Figures show aggregates, advertiser names and Meta's own labels.
- **Reproducibility.** Random steps use a fixed seed (538). The language-model scores for viewed content depend on which captions are sampled, and they vary between samples by a few points on the log-odds scale. Read them as approximate.
- **Limitations.** The data covers one account and one week of ads (October 23–30, 2026), since Meta keeps about seven days of ad history per download. The export has no watch time, no video or audio content, no lookalike-audience information, and no dates for interests or advertiser lists. All results are associations, not causal effects.
