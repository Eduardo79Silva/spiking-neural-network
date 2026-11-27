# Spiking Neural Network

**An experimental Python sandbox for spiking-neuron simulation, plasticity, and EEG motor-imagery preprocessing.**

This repository implements a small spiking neural network simulator around leaky integrate-and-fire (LIF) neurons. It is used to explore temporal coding and spike-timing-dependent plasticity (STDP), with an early preprocessing and experiment path for EEG motor-imagery data.

**Status:** Research prototype. Core simulation components and EEG preprocessing are present, but the EEG experiment does not yet report held-out classification performance.

## Implemented components

- **LIF neuron model** with membrane integration, threshold crossing, reset, refractory period, and an adaptive threshold term.
- **Spiking layers and synapses** with dense weight matrices and current propagation.
- **Poisson rate encoding** for converting input values into time-distributed spike trains.
- **Pair-based STDP** with pre/post spike traces, potentiation/depression terms, and bounded synaptic weights.
- **Experiment recording** for spike activity, weight statistics, and periodic weight snapshots.
- **Visualization utilities** for raster plots, firing rates, weight distributions, and weight heatmaps.
- **MNIST data path** for basic image-input experiments.
- **EEG preprocessing path** using MNE and SciPy for motor-imagery experiments.

## EEG motor-imagery pipeline

`loaders/eeg.py` implements an initial preprocessing path for PhysioNet EEG Motor Movement/Imagery files:

1. Read EDF recordings with MNE and normalize channel naming.
2. Attach the standard 10–20 montage and identify selected EOG channels.
3. Apply an 8–30 Hz band-pass filter.
4. Fit ICA and attempt EOG artifact-component identification using `Fp1`.
5. Extract left- and right-hand motor-imagery epochs, using the `C3`, `Cz`, and `C4` channels.
6. Compute power spectral density (PSD) features and normalize each epoch.

`run_eeg.py` currently selects five subjects and runs `R04`, `R08`, and `R12`, then creates a two-output-neuron SNN experiment with STDP on the input-to-hidden connection.

### Evaluation status

The current EEG script creates a random train/test split, but the test partition is not used for evaluation. It trains on the training partition and derives output-neuron label assignments from those same training samples. It does **not** calculate held-out accuracy, compare against a conventional baseline, or provide a subject-independent validation result.

Consequently, this repository should not be presented as a working or clinically validated BCI, and no EEG classification accuracy is claimed here. The next research step is to define a leakage-resistant subject-wise protocol, make the readout/evaluation explicit, and compare it with reproducible baselines.

## Getting started

### Requirements

- Python 3.10 or later (the CI workflow currently targets Python 3.10–3.12)
- Dependencies listed in `requirements.txt`
- Internet access on first run if MNIST needs to be downloaded

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Run the MNIST experiment

```bash
python main.py --timesteps 100 --seed 42 --record-every 1000
```

The current entry point loads MNIST training data, runs the SNN, records activity/weights, and opens diagnostic plots. Although an `--experiment` argument is parsed, it is not currently wired to select distinct experiment implementations.

### Run the EEG experiment

Download the required PhysioNet EEG Motor Movement/Imagery EDF files separately and place them in the structure expected by `run_eeg.py`:

```text
data/eeg/
├── S001/
│   ├── S001R04.edf
│   ├── S001R08.edf
│   └── S001R12.edf
├── S002/
│   └── ...
└── ...
```

The current script expects subjects `S001` through `S005` and runs `R04`, `R08`, and `R12` for each subject.

```bash
python run_eeg.py
```

Preprocessed epoch files are cached under `data/loaded_eeg/`. Dataset files and cache artifacts are not included in the repository.

## Repository layout

| Path                    | Responsibility                              |
| ----------------------- | ------------------------------------------- |
| `neuron.py`             | LIF neuron dynamics and adaptive threshold  |
| `layers/`               | Population/layer state and stepping         |
| `synapse.py`            | Dense connectivity and current propagation  |
| `rules/stdp.py`         | STDP weight updates                         |
| `network.py`            | Sample/time-step execution and recording    |
| `loaders/`              | MNIST and EEG data loading/preprocessing    |
| `experiments/`          | Small simulation experiments                |
| `analysis.py`, `utils/` | Analysis, recording, encoding, and plotting |
| `run_eeg.py`            | EEG experiment entry point                  |

## Current limitations and next steps

- Add unit tests for neuron dynamics, reset behaviour, STDP timing, and network state transitions. The current GitHub Actions workflow runs Pylint only; it is not a behavioural test suite.
- Make all experiment entry points explicit and remove unused CLI options.
- Seed all stochastic sources, including the PyTorch-based Poisson encoder, and record configuration with every run.
- Use subject-independent EEG splits; keep the test set untouched until final evaluation.
- Add output-neuron readout training or a documented assignment rule, then report accuracy, confusion matrices, and per-subject results.
- Compare against conventional baselines and publish scripts/configuration sufficient to reproduce results.

## References

- Dayan, P. & Abbott, L. F. (2001). _Theoretical Neuroscience_. MIT Press.
- Gerstner, W. et al. (2014). _Neuronal Dynamics_. [Free online edition](https://neuronaldynamics.epfl.ch/)
- [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
- [MNE-Python](https://mne.tools/)

## License

MIT
