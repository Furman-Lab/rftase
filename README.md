# RFTASE

Prediction of multiple-turnover (MTO) farnesyltransferase substrates from
AlphaFold3 embeddings of FTase-peptide complexes.

Companion code for *Structure-based discovery and validation of
farnesyltransferase substrates using AlphaFold3*.

## Usage

```bash
pip install -r requirements.txt
```

Three scripts, each reading the files listed at its top, all in `data/`.

### `rftase.py`

The classifier and the scan. Runs in seconds.

```bash
python rftase.py
```

- ten-fold cross-validation on the 329 training peptides: accuracy, balanced
  accuracy, ROC AUC and the per-class report
- the independent test set: accuracy, ROC AUC and the confusion matrix
- the remaining CXXX' sequences, scored with the model reported in the paper
  and with a model refitted on all the training data, the rank correlation
  between the two, and how many sequences pass the stringent threshold under
  each
- the 32 sequences reported as candidates, with their score under both models

Writes `data/scan_scored.csv`.

### `table_s1.py`

Table S1: the AF3-derived metrics and RFTASE, compared. Runs in about a minute.

```bash
python table_s1.py
```

Every peptide was modelled five times, so each metric is first reduced to one
value per peptide by taking that peptide's best model, which is a different
model for each metric: the highest peptide pLDDT, the lowest interface PAE,
and for the hydrogen bonds the model whose two key bonds are shortest in
total, keeping the worse of its two. The hydrogen bond cut-off is not fixed in
advance: it is the crystallographic distance of 2.9 A, from PDB 1TN6, plus one
standard deviation of the training MTO distances.

Reports TP and FP rates with Wilson intervals, F1, balanced accuracy, AUC with
a stratified bootstrap interval, and a one-sided Mann-Whitney test with a
Bonferroni correction over all the tests in the table. Writes
`data/table_s1.csv`.

### `permutation_test.py`

A control for the size of the feature set: 384 features for 329 peptides. The
whole cross-validation is repeated with the class labels randomly permuted, so
that no real relationship between the embeddings and the labels remains. Takes
about ten minutes, and is not needed to reproduce the figures.

```bash
python permutation_test.py
```

Writes `data/permutation_null.csv`, the whole null distribution.

To keep a copy of any of these runs:

```bash
python rftase.py | tee run_output.txt
```

## Data

| file | contents |
|---|---|
| `train_validation_mean_embeddings_labeled.csv` | 329 training peptides: the mean-pooled AF3 embedding of each complex and its experimental class |
| `test_mean_embeddings_labeled.csv` | the 29 peptides of the independent test set, same format |
| `ND_mean_embeddings.csv.zip` | the 7,642 scanned sequences with no experimental classification, same format |
| `train_and_nd_af3_structural_scores.txt` | AF3 structural scores for every model of every training and unannotated sequence |
| `test_af3_structural_scores.txt` | the same, for the test set |
| `reported_candidates.txt` | the 32 sequences reported as predicted candidates (Table 1A and 1B) |

Each embedding file has a `peptide` column, an `Exp_Result` column where the
peptides are classified, and 384 feature columns. The features are the AF3
single representation of the complex, averaged over the 747 retained tokens;
the Methods describe which tokens were dropped and why.

Each structural score file has five rows per peptide, one for each AF3 model,
with peptide pLDDT, interface PAE, peptide backbone RMSD, the zinc to cysteine
distance and the two conserved hydrogen bond distances.

Sequences whose `Exp_Result` is not MTO, STO or NON are excluded from training
and evaluation, and the scripts say how many.

The files written by the scripts, `scan_scored.csv`, `table_s1.csv` and
`permutation_null.csv`, also land in `data/`.

## Settings

- random forest: 300 trees, maximum depth 5, minimum 10 samples per leaf,
  class weights balanced by class frequency, `random_state=42`
- cross-validation: stratified ten-fold with shuffling, `random_state=1`
- decision boundary 0.50; stringent threshold 0.65

The versions pinned in `requirements.txt` matter. The reported test-set figures
were produced with scikit-learn 1.6.1; later versions shift the scores of
peptides that sit near the 0.50 decision boundary, which moves the test-set
rates by a few peptides.

The scores reported in the paper come from the classifier and scaler left by
the final cross-validation fold, trained on 297 of the 329 training peptides.
That model was never exposed to the test set or to the unannotated CXXX'
sequences, which include all newly reported candidates. The script reports
this model alongside a model refitted on all the training data.

The structural models were generated with AlphaFold3 through a local
implementation (https://github.com/Kuhlman-Lab/alphafold3, commit c6d8e0a)
and, for Supplementary Fig. S7, with LocalColabFold
(https://github.com/YoshitakaMo/localcolabfold, ColabFold v1.5.5, commit
406d4c6). Neither is part of this repository.

## License

MIT; see `LICENSE`.
