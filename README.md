# Multimodal User Identification in Augmented Reality

Data and analysis code for the study **Multimodal User Identification in Augmented Reality: Cross-Session and Open-Set Evaluation**.

Gaze, head and hand signals from 55 participants were recorded with Microsoft HoloLens 2. A three-branch LSTM and an ExtraTrees classifier are evaluated for intrasession identification, cross-session identification and open-set recognition of non-enrolled users.

## Contents
- `AR_biometrics_analysis.ipynb`: executed notebook that reproduces every table and figure in the paper
- `InteractionEvents-Dataset.csv`: development export (10,030 events, 55 participants)
- `InteractionEvents-Prediction-UnseenData-Dataset.csv`: later-session export (five returning participants)
- `predictions/`: saved outputs of all fitted models (`.npz`)
- **Release:** `AR_biometrics_lstm_checkpoints.zip`, the weights of all 33 trained LSTM models; unpack into `predictions/`
- `ProjectCode_*`: Unity scripts of the data-collection application

## Run
    pip install numpy==2.5.3 pandas==3.0.5 scikit-learn==1.9.1 scipy==1.18.1 torch==2.15.0 matplotlib nbconvert ipykernel
    AR_DATA=InteractionEvents-Dataset.csv AR_LATER=InteractionEvents-Prediction-UnseenData-Dataset.csv \
      jupyter nbconvert --to notebook --execute AR_biometrics_analysis.ipynb

With `RUN_TRAINING = False` (first code cell), the saved outputs are loaded and all tables and figures are regenerated in about a minute; Section 15 checks that every LSTM checkpoint reproduces its reported predictions. With `RUN_TRAINING = True`, all models are retrained (about 5 h on a 2-core CPU).

The data contain no participant names; participants are identified only by numeric study identifiers.
