# GAN on MNIST

A basic **Generative Adversarial Network** in PyTorch that learns to generate handwritten digits from the MNIST dataset.

- **Generator:** fully connected network, 128-d noise → 256 → 512 → 1024 → 784 (28×28), `Tanh` output
- **Discriminator:** fully connected network, 784 → 512 → 256 → 128 → 64 → 1, `Sigmoid` output
- **Loss / optimiser:** binary cross-entropy, Adam (lr = 2e-4), batch size 100

## Setup

```bash
git clone https://github.com/ahsanfarooqui/gans-mnist.git
cd gans-mnist
pip install -r requirements.txt
```

## Training

```bash
python training.py                       # 100 epochs; MNIST downloads to ./data
python training.py --epochs 30 --batch-size 128 --seed 42
python training.py --help
```

- A grid of 64 samples from a fixed noise vector is saved to `samples/epoch_XXX.png` after every epoch, so you can watch the generator improve.
- The trained generator is saved to `generator.pth`.
- A GPU is used automatically if available.

**Google Colab:** upload the three `.py` files and run `!python training.py --data-dir /content/drive/MyDrive` after mounting Drive (or just use the default `./data`).

## Generating digits

```bash
python testing.py                        # shows a 4×4 grid from generator.pth
python testing.py -n 64 --save digits.png
```

## Files

| File | Purpose |
|------|---------|
| `model.py` | `Generator`, `Discriminator` and the noise sampler (shared by both scripts) |
| `training.py` | Training loop with CLI options and per-epoch sample grids |
| `testing.py` | Loads `generator.pth` and plots or saves generated digits |

## Changelog

- `training.py` no longer requires Google Colab: the unconditional `drive.mount()` made it crash everywhere else.
- Average losses are now divided by the number of batches (they used to be divided by the last batch index).
- Removed the deprecated `torch.autograd.Variable` and unused imports, and moved the model into a shared module.
- `testing.py` shows a single grid instead of opening ten separate windows.
- Generator weights saved by the old script still load (layer names are unchanged).
