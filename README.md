# Multimodal User Identification in Augmented Reality

Data and analysis code for the study **Multimodal User Identification in Augmented Reality: Cross-Session and Open-Set Evaluation**.

Gaze, head and hand signals from 55 participants were recorded with Microsoft HoloLens 2. A three-branch LSTM and an ExtraTrees classifier are evaluated for intrasession identification, cross-session identification and open-set recognition of non-enrolled users.

## Contents
- `AR_biometrics_analysis.ipynb`: executed notebook that reproduces every table and figure in the paper
- `heldout_lstm_five_seeds.py`: supplementary script for the five-seed held-out-session LSTM evaluation (seeds 43–46 added to seed 42)
- `InteractionEvents-Dataset.csv`: development export (10,030 events, 55 participants)
- `InteractionEvents-Prediction-UnseenData-Dataset.csv`: later-session export (five returning participants)
- `predictions/`: saved outputs of all fitted models (`.npz`)
- `tables/lstm_heldout_per_seed.csv`: per-seed held-out-session LSTM accuracy
- **Release:** the weights of all 61 trained LSTM models in two archives; unpack both into `predictions/`
   - `AR_biometrics_lstm_checkpoints.zip`: 33 LSTM checkpoints verified by the analysis notebook
  - `AR_biometrics_lstm_heldout_checkpoints_s43-46.zip`: 28 additional held-out-session checkpoints (seeds 43–46, 7 folds each), verified by the supplementary script
- `ProjectCode_*`: Unity scripts of the data-collection application

## Run
    pip install numpy==2.5.3 pandas==3.0.5 scikit-learn==1.9.1 scipy==1.18.1 torch==2.15.0 matplotlib nbconvert ipykernel
    AR_DATA=InteractionEvents-Dataset.csv AR_LATER=InteractionEvents-Prediction-UnseenData-Dataset.csv \
      jupyter nbconvert --to notebook --execute AR_biometrics_analysis.ipynb

With `RUN_TRAINING = False` (first code cell), the saved outputs are loaded and all tables and figures are regenerated in about a minute; Section 15 of the analysis notebook verifies 33 LSTM checkpoints. The supplementary script verifies the 28 additional held-out-session checkpoints, bringing the total to 61. With `RUN_TRAINING = True`, all models are retrained (about 5 h on a 2-core CPU).

The five-seed held-out-session LSTM result is produced by the supplementary script, run from the repository folder:

    AR_DATA=InteractionEvents-Dataset.csv AR_LATER=InteractionEvents-Prediction-UnseenData-Dataset.csv \
      python heldout_lstm_five_seeds.py

It writes `tables/lstm_heldout_per_seed.csv`, prints the mean ± SD accuracy across seeds 42–46, and checks that the 28 additional checkpoints reproduce their saved predictions.

The data contain no participant names; participants are identified only by numeric study identifiers.
