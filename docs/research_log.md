# Research report and log (informal)

Arushi Nirmal, San José State University, CS 180, Fall 2026. Advisor: Prof. William Andreopoulos.

This is the informal companion to the paper ([`report/report.pdf`](../report/report.pdf), LaTeX in
[`paper/`](../paper)). It records what is not in the paper: what changed after feedback, design
decisions, problems along the way, the datasets, and the commands used.

## 1. The result in five lines

* Next-day direction models barely beat a coin flip: accuracy 0.512, 0.512 and 0.507, vs 0.502 for a shuffled-label control.
* Their SHAP and LIME explanations are fragile: they change with the explainer, the seed, the training sample and a small input nudge.
* A model with no skill is *almost* as stable as the real one (top-3 Jaccard 0.593 vs 0.624 across seeds).
* Volatile markets do not make it worse: 0 of 52 tests.
* No model and explainer pair passes all six success criteria.

## 2. Changes after the November feedback

| Feedback (2026-11-10) | What was done | Where |
|---|---|---|
| "Both links are weak" → expand | The two links, explanation → model and model → market, are each explained: how each can break, and which audit tests it | Paper, Section 1 |
| Second paragraph can be the motivation, expand | New motivation section | Paper, Section 1.1 |
| Define success vs. failure | Six criteria with thresholds, plus a verdict table computed from the results | Paper, Sections 4 and 6.7; `src/xaiaudit/criteria.py`; `results/tables/success_criteria.md` |
| Find a crypto workshop (arXiv for sure) | Shortlist with checked deadlines | `docs/venues.md` |
| List of assets on GitHub | Coins, files, checksums, models, software | `assets.txt` |
| Overleaf of the paper (2026-12-10) | LaTeX source with BibTeX, plus a zip to upload | `paper/` |
| Datasets noted clearly (2026-12-10) | Source, dates, columns, license, checksums | `assets.txt`, `data/README.md` |

**A correction.** Version 1.0 said the no-skill control is "equally stable". While writing the
criteria, the real and control models were compared point by point for the first time. The real
XGBoost is slightly more stable under retraining: +0.031 [0.005, 0.056] across seeds and +0.027
[0.011, 0.041] across bootstraps. For explainer agreement (+0.035 [−0.004, 0.075]) and for
perturbation (+0.018 [−0.022, 0.057]) there is no clear difference. The wording is now "almost as stable".
No original number changed.

**Second check (2026-12-19).** All result numbers, the method description and the references were
checked again against the tables, the code and the publishers' records. No result changed. Fixed:

* Jaccard was read as a share. A Jaccard of 0.324 is 1.35 of three features in common, not "a third".
* Pinky and Akula (2024) is a literature review, so it no longer stands as the example of a paper that
  reports accuracy with feature importance. Dal Lago et al. (2026) was added for that.
* "Not worse in volatile regimes" is now "no evidence that it is worse", because small effects cannot be ruled out.
* "The only robust regime effect is in accuracy" ignored two significant MLP results. Most of the
  MLP/LIME one is LIME's own noise (0.077 of 0.109).
* Small method details: how the MACD signal is scaled, and the MLP's random early-stopping split.

## 3. Datasets

Five daily CSV files from Coin Metrics Community Data: BTC, ETH, ADA, LINK and LTC, 2017-12-01 to
2026-05-22, 3095 days per coin. Only the date, `PriceUSD` and `volume_reported_spot_usd_1d` columns are used.
Nothing else was downloaded, and there is no synthetic data. File names, sizes and checksums are in
[`assets.txt`](../assets.txt). The files are in [`data/raw/`](../data/raw).

## 4. Decisions and problems not in the paper

* **LTC instead of SOL.** The proposal listed SOL, but its volume history is missing in this dataset.
* **No gap filling.** The loader stops on a missing or duplicate day, so a data problem cannot be hidden.
* **Close-only data.** There is no open/high/low, so no candle or range-based features.
* **The MACD trio is exactly collinear.** It was kept on purpose, because real papers use such features.
* **Same seeds for noise floor and perturbation.** Repeat *r* uses the same explainer seed in both, so the difference comes only from the input.
* **7 of the 55 folds have no volatile test day,** because the 2021–2026 test period is calmer than the early training years.
* **`lime` can fail to install on Python 3.13.** The README has a workaround.
* **Reference list.** The proposal did not include Krishna et al. (2022), the main paper on explainer disagreement. It was added. The proposal also cited S-LIME and the crypto-forecasting paper in swapped weeks.
* **The criteria came late.** Their thresholds were set after the results were known, and the paper says so.

## 5. Command log

### Setup (2026-10-20)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt nbformat nbconvert ipykernel
brew install pandoc typst
```

### Experiments and tests (2026-10-20)

```bash
.venv/bin/python run_all.py --quick                                  # smoke test, 16.2 s
.venv/bin/python -W ignore run_all.py > results/full_run.log 2>&1    # full run, 310.3 s
.venv/bin/python -W ignore run_all.py --analysis-only                # tables and figures only
.venv/bin/python -m pytest -v -p no:cacheprovider --durations=5      # 25 tests, saved in results/pytest_output.txt
.venv/bin/python report/check_numbers.py                             # numbers in the paper vs results/
./report/build.sh                                                    # report.pdf
```

A fresh clone was then installed, tested and run in full. Every result file matched
(`results/reproduction_check.log`).

### Revision (2026-12-19)

```bash
git clone https://github.com/arushiSH5-cyber/crypto-xai-audit.git
uv venv --python 3.12 venv && uv pip install --python venv/bin/python -r requirements.txt
python -m pytest -q                                   # 27 tests, 2 of them new
python run_all.py                                     # full rerun in a separate clone with the pinned versions
python -c "import sys; sys.path.insert(0, 'src'); from xaiaudit.config import get_config; from xaiaudit.criteria import run_criteria; run_criteria(get_config())"
python report/check_numbers.py report/report.md README.md docs/*.md
./report/build.sh                                     # main.tex, overleaf-project.zip, report.pdf (now through LaTeX)
```

**Reproduction result.** With the versions in `requirements-lock.txt`, the full rerun gave the same cache
files, tables and figures, byte for byte. Only the timings in `run_log.json` differ. (That rerun used 5
parallel workers instead of 2; each coin is seeded on its own, so this does not affect the numbers.)

## 6. Still open

* Choose a venue and submit (see `docs/venues.md`).
* Cut the paper to the venue's page limit and template.
* Run the audit on grouped features and on a model with real skill (paper, Future Work).
