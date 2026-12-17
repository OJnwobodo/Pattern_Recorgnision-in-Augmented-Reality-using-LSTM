# LSTM checkpoints

The weights of all 61 trained LSTM models are provided in two archives attached to the release `paper-reproducibility-v1`. Unpack both into `predictions/`.

## Original checkpoints (33 models)

[Download AR_biometrics_lstm_checkpoints.zip](https://github.com/OJnwobodo/Pattern_Recorgnision-in-Augmented-Reality-using-LSTM/releases/download/paper-reproducibility-v1/AR_biometrics_lstm_checkpoints.zip) (303 MiB).

The archive contains the 33 LSTM checkpoints verified in the [analysis notebook](AR_biometrics_analysis.ipynb) in this repository.

SHA-256: `d17a5790b5ec3ceaa56495bdf68c08a0b81c431cdb8c78f698a9f937b601cb62`

## Additional held-out-session checkpoints (28 models)

[Download AR_biometrics_lstm_heldout_checkpoints_s43-46.zip](https://github.com/OJnwobodo/Pattern_Recorgnision-in-Augmented-Reality-using-LSTM/releases/download/paper-reproducibility-v1/AR_biometrics_lstm_heldout_checkpoints_s43-46.zip) (257 MiB).

The archive contains the 28 held-out-session LSTM checkpoints for seeds 43–46 (7 folds each), verified by the supplementary script [heldout_lstm_five_seeds.py](heldout_lstm_five_seeds.py).

SHA-256: `4870c8fdafccca8c1781db1edf7968221cfd7b09def5f0eeb33bb02d3700938c`
