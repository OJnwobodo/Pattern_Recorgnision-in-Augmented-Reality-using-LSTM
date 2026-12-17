# Held-out-session LSTM evaluation over five model seeds (42-46).
# Runs the setup cells of AR_biometrics_analysis.ipynb, then trains (or, if the
# prediction files are present in predictions/, loads) the LSTM for each of the
# seven held-out-session folds and seeds 43-46. Seed 42 is the notebook's own run.
# Usage (from the repository folder, with the data in data/):
#     python heldout_lstm_five_seeds.py
import json, os
os.environ.setdefault('AR_DATA', 'data/InteractionEvents-Dataset.csv')
os.environ.setdefault('AR_LATER', 'data/InteractionEvents-Prediction-UnseenData-Dataset.csv')
os.environ.setdefault('AR_PRED', 'predictions')
nb = json.load(open('AR_biometrics_analysis.ipynb'))
code_cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
# setup, windowing, partitions, models and metrics cells, found by content so that
# added or moved cells in the notebook do not break this script
for marker in ['import os, sys, time, warnings, platform', "DEV = os.environ.get('AR_DATA'",
               "meta['enrolled']", 'class MultiBranchLSTM', 'from sklearn.metrics import roc_auc_score']:
    exec(next(c for c in code_cells if marker in c), globals())

for s in range(43, 47):
    for f in range(NF):
        run_lstm(f'lstm_xs_all22_f{f}_s{s}', 'all22', 'xs', s, f=f)

# Verify that each saved checkpoint (.pt) reproduces its saved test-window logits
ok = []
for s in range(43, 47):
    for f in range(NF):
        name = f'lstm_xs_all22_f{f}_s{s}'
        if not os.path.exists(f'{PRED}/{name}.pt'): continue
        X, dims = featset('all22'); tr, va, te, unk, users = design('xs', f, None, 'all')
        mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd < 1e-9] = 1; Z = ((X - mu) / sd).astype(np.float32)
        m = MultiBranchLSTM(dims, len(users)); m.load_state_dict(torch.load(f'{PRED}/{name}.pt')); m.eval()
        ok.append(np.allclose(lstm_out(m, Z[te])[0], load(name)['L_te'], atol=1e-4))
if ok: print(f'{len(ok)} held-out-session checkpoints; all reproduce the saved predictions: {all(ok)}')

def pooled(s):
    yt, yp = [], []
    for f in range(NF):
        a, b = labels(load(f'lstm_xs_all22_f{f}_s{s}'), 'te'); yp.append(a); yt.append(b)
    return np.concatenate(yt), np.concatenate(yp)

rows = []
for s in range(42, 47):
    yt, yp = pooled(s); lo, hi = boot(yt, yt == yp)
    rows.append(dict(seed=s, accuracy=(yt == yp).mean() * 100,
                     balanced_acc=balanced_accuracy_score(yt, yp) * 100, ci95=f'{lo:.1f}-{hi:.1f}',
                     majority=round(pd.Series(yt).value_counts(normalize=True).iloc[0] * 100, 2), windows=len(yt)))
R = pd.DataFrame(rows); R.to_csv('tables/lstm_heldout_per_seed.csv', index=False)
print(R.round(2).to_string(index=False))
print(f'LSTM held-out-session accuracy over five seeds: {R.accuracy.mean():.2f} ± {R.accuracy.std(ddof=1):.2f}% '
      f'(balanced {R.balanced_acc.mean():.2f} ± {R.balanced_acc.std(ddof=1):.2f}%)')
