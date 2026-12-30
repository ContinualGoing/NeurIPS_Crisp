

# Crisp

Crisp is a PyTorch project for long-term time-series forecasting. It supports common forecasting benchmarks such as ETT, Weather, Electricity, Traffic, Exchange, Solar, ILI, and PEMS-style datasets, and includes the full workflow for data loading, training, validation, testing, and result logging.

The main model is implemented in `models/Crisp.py`. It combines seasonal-trend decomposition, RevIN normalization, temporal inception embedding, FFT-based frequency feature extraction, and adaptive sparse attention.

## Project Structure

```text
.
|-- run.py                     # Main entry: arguments, training, testing
|-- scripts/
|   `-- Crisp.sh               # Batch experiment script
|-- exp/
|   `-- exp_main.py            # Training, validation, and testing logic
|-- models/
|   `-- Crisp.py               # Crisp model definition
|-- data_provider/
|   |-- data_factory.py        # Dataset and DataLoader factory
|   `-- data_loader.py         # Dataset classes
|-- layers/                    # RevIN, decomposition, and network components
`-- utils/                     # Metrics, learning-rate scheduling, and utilities
```

Note: `exp/exp_main.py` imports `exp.exp_basic.Exp_Basic`. Please make sure `exp/exp_basic.py` exists in your local copy before running experiments.

## Environment

Recommended environment:

- Python 3.9+
- PyTorch
- NumPy
- pandas
- scikit-learn
- matplotlib
- entmax

Install dependencies:

```bash
pip install torch numpy pandas scikit-learn matplotlib entmax
```

If you use GPU acceleration, install the PyTorch version that matches your CUDA version.

## Dataset

Download the datasets from either link:

- Google Drive: <https://drive.usercontent.google.com/download?id=1NF7VEefXCmXuWNbnNe858WvQAkJ_7wuP&export=download&authuser=0>
- Baidu Netdisk: <https://pan.baidu.com/share/init?surl=r3KhGd0Q9PJIUZdfEYoymg&pwd=i9iy>

Baidu extraction code: `i9iy`

After downloading, place the dataset files under `dataset/` in the project root:

```text
dataset/
|-- ETTh1.csv
|-- ETTh2.csv
|-- ETTm1.csv
|-- ETTm2.csv
|-- weather.csv
|-- electricity.csv
|-- traffic.csv
|-- exchange_rate.csv
|-- solar_process.csv
```

The data path is controlled by:

- `--root_path`: directory containing the dataset files
- `--data_path`: selected dataset file name

For example, if `ETTh1.csv` is located at `./dataset/ETTh1.csv`, use:

```bash
--root_path ./dataset --data_path ETTh1.csv
```

## Quick Start

The project provides a batch experiment script:

```bash
bash scripts/ETTh1.sh
```

Before running it, update the dataset path in the script:

```bash
datapatch=./dataset
```

## Citation

If you use this code in an academic paper or project, please cite the corresponding paper or repository after the official citation information is available.

