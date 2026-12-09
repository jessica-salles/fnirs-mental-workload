# Can brain signals tell low and high mental workload apart?

**A learning project: applying a standard data workflow to fNIRS brain signals**

> This project is for learning purposes. I took the workflow I learned for business data (cleaning, exploratory analysis, charts, a simple classification model and careful validation) and applied it to brain signals. I kept it simple on purpose: averages and slopes, with no advanced signal processing or deep learning. The model is **not meant for real decisions** about people.

## The data

I used the **Tufts fNIRS to Mental Workload dataset** (CC-BY-4.0). It contains fNIRS recordings from the forehead of 68 participants. Each participant did 16 blocks of an n-back working-memory task at four difficulty levels (0-, 1-, 2- and 3-back).

fNIRS uses near-infrared light to estimate changes in **oxygenated** and **deoxygenated** hemoglobin in the prefrontal cortex. When a region works harder, oxygenated hemoglobin usually goes up and deoxygenated hemoglobin goes down.

## What I did

1. **Looked at the raw signal** of one participant across the session.
2. **Averaged the response** by workload level across all participants.
3. **Turned the signal into a table.** I cut 30-second windows and computed the mean and slope of each of the 8 signals, for 2,176 windows with 16 features each ([`src/prepare_features.py`](src/prepare_features.py)).
4. **Explored the data** with `groupby` and box plots.
5. **Built a baseline model** (logistic regression) for 0-back versus 2-back, compared with a chance-level dummy model.
6. **Tested on new people:** the model was always evaluated on participants it had never seen. I also showed how a careless random split creates **data leakage**.

## Main results

- **Average response:** oxygenated hemoglobin is higher and deoxygenated hemoglobin is lower during 2- and 3-back than during 0-back, as expected. Individual windows overlap a lot, though.
- **Logistic regression:** about **62%** accuracy on new participants, against 50% for chance.
- **Data leakage:** with overlapping windows and a random forest, a random split shows **92%** accuracy. Tested on new people, the same model gets **68%**. The 92% is an illusion created by near-duplicate windows of the same person in training and testing.

![Data leakage example](reports/figures/model_accuracy.png)

## What I learned

- **The same workflow works for brain signals:** understand the data, reshape it into a table, explore, build a baseline, validate.
- **Reading fNIRS data:** what oxygenated and deoxygenated hemoglobin mean, and what response to expect.
- **Data leakage:** how a careless split can make a weak model look excellent, and why the split must match the real question.
- **Honest reporting:** comparing with chance, and stating clearly what the model cannot do.

## Limitations

- **Simple approach:** simple features and models.
- **Lab setting:** a controlled lab task with young adults, unlike real work.
- **Ethics:** using brain signals at work raises privacy and consent questions, and a model this uncertain should **never be used to judge individuals**.

## How to run it

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook analysis.ipynb
```

The processed features are included in the repository. To rebuild them from the original data, download `fNIRS_data/band_pass_filtered/whole_data` from the [dataset page](https://tufts-hci-lab.github.io/code_and_datasets/fNIRS2MW.html) and run:

```bash
python src/prepare_features.py path/to/whole_data
```

## Tools

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · Jupyter

## Source and license

Huang Z, Wang L, Blaney G, Slaughter C, McKeon D, Zhou Z, Jacob RJK, Hughes MC (2021). The Tufts fNIRS Mental Workload Dataset & Benchmark for Brain-Computer Interfaces that Generalize. *NeurIPS Datasets and Benchmarks Track*. The data are used under the CC-BY-4.0 license. The files in `data/` are derived from that dataset, and `data/example/sub_1.csv` is one original participant file, included for the plots.

**Context:** Herff et al. (2014), *Front Hum Neurosci* 7:935, https://doi.org/10.3389/fnhum.2013.00935; Wang, Yu & Shi (2025), *Work* 81(1):2198–2206, https://doi.org/10.1177/10519815241306414.
