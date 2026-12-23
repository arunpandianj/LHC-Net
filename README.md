# LHC-Net

Three-class classification of lung histopathology tiles (adenocarcinoma, benign tissue, squamous cell carcinoma) with a frozen pathology encoder (Midnight-12k), a two-layer classification head and averaging over four tile orientations.

## Data
- LC25000, lung subset, original release (folders `lung_aca`, `lung_n`, `lung_scc`)
- LungHist700 (images and metadata csv), used for external testing only

`splits/split_manifest.csv` lists for every LC25000 lung tile its class, its source group and its assignment in the source-grouped split (`grouped`), the five grouped cross-validation folds (`cv0` to `cv4`) and a file-level random split (`random`). Split seed: 42.

## Usage
```
pip install -r requirements.txt
python extract_features.py --lc25000 /path/to/LC25000 --lunghist700 /path/to/LungHist700
python train.py --split grouped
python evaluate.py --split grouped
```
Use `--split cv0` ... `--split cv4` for the cross-validation folds. Hyperparameters and seeds are in `config.json`. Features are extracted once; training the head takes seconds per seed on a GPU. Tested on NVIDIA Tesla T4 GPUs with Python 3.13 and PyTorch 2.11.

## License of the encoder
The encoder weights are downloaded from the Hugging Face model `kaiko-ai/midnight` and are subject to their own license.
