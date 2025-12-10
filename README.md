
# Fashion MNIST GAN Experiment

This repository contains a complete, reproducible experiment for training a Generative Adversarial Network (GAN) on the [Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist) dataset using TensorFlow 2 and Keras 3.

The project is notebook driven: one notebook trains the model and writes all runs, a second notebook reloads the trained generator and explores the learned distribution.

---

## Project structure

```text
.
├── README.md
├── artifacts/      # saved models/images/logs from my runs
│   ├── images/     # Generated samples saved during training
│   ├── logs/       # CSV logs, TensorBoard logs, text summaries
│   └── models/     # Saved Keras generator and discriminator
├── fashion_mnist_gan_experiment.ipynb   # Training and logging
├── inference.ipynb                      # Load trained generator and sample
└── requirements.txt
````

### Artifacts at a glance

The repository already includes artifacts from a full training run, so you can inspect results without retraining.

* `artifacts/models/`

  * `generator_fashion_mnist.keras`
  * `discriminator_fashion_mnist.keras`
* `artifacts/logs/`

  * `training_log.csv`
  * `run_summary.txt`
  * `tensorboard/` (scalars and graphs for TensorBoard)
* `artifacts/images/`


### Here are some example images from the trained generator:

Training progress over time:

![Training progress](artifacts/images/gan_training_progress.gif)

Generated sample grid:

![Generated sample grid](artifacts/images/gan_sample_16x16_grid.png)

Contact sheet examples:

![Contact sheet examples](artifacts/images/gan_contact_sheet_examples.png)

---

## Environment and dependencies

This project was developed with:

* Python 3.9 or 3.10
* TensorFlow 2.16
* Standalone Keras 3.x
* Jupyter

Install dependencies:

```bash
git clone https://github.com/montekkundan/fashion-mnist-gan.git
cd fashion-mnist-gan

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

---

## Running the training experiment

The main notebook is `fashion_mnist_gan_experiment.ipynb`. It covers:

* GPU check and environment info
* Dataset loading and preprocessing with `tensorflow_datasets`
* Definition of generator and discriminator
* A custom `FashionGAN` training loop
* Callbacks for:

  * TensorBoard logging
  * CSV logging
  * Image snapshots per epoch
  * Generator checkpointing
  * Optional early stopping
* A small benchmark cell to estimate wall clock training time

Steps:

1. Start Jupyter

   ```bash
   jupyter lab
   # or
   jupyter notebook
   ```

2. Open `fashion_mnist_gan_experiment.ipynb`.

3. If you only want to reproduce the full run, set the epoch count cell to the desired value, for example:

   ```python
   TRAIN_EPOCHS = 2000      # for a full run on a GPU
   EPOCHS_TO_ESTIMATE = 2000
   ```

4. Run the notebook top to bottom.

   On a modern GPU (for example an A100 class card), 2000 epochs on Fashion MNIST takes a few hours ( ~ 2 hours). The benchmark cell in the notebook prints an estimate based on your hardware.

As the notebook runs it will populate:

* `runs/fashion_mnist_gan_v1/checkpoints/` with the best generator and discriminator
* `runs/fashion_mnist_gan_v1/images/` with four generated images per epoch
* `runs/fashion_mnist_gan_v1/logs/` with:

  * scalar curves for `d_loss` and `g_loss`
  * CSV logs
  * a short text summary of the run

You can point TensorBoard at the log directory:

```bash
tensorboard --logdir runs/fashion_mnist_gan_v1/logs/tensorboard
```

Then open the link that TensorBoard prints in the terminal.

---

## Using the trained generator (inference only)

If you prefer not to retrain and just want to sample from the trained GAN, use `inference.ipynb`.

This notebook:

* Loads `artifacts/models/generator_fashion_mnist.keras`
* Samples new latent vectors
* Generates Fashion MNIST style images
* Plots them in a grid
* Provides small utilities to browse images saved during training

A typical sampling cell looks like:

```python
LATENT_DIM = 128
np.random.seed(42)
z = np.random.randn(16, LATENT_DIM).astype("float32")

imgs = generator(z, training=False).numpy()

fig, ax = plt.subplots(4, 4, figsize=(6, 6))
idx = 0
for r in range(4):
    for c in range(4):
        ax[r, c].imshow(np.squeeze(imgs[idx]), cmap="gray")
        ax[r, c].axis("off")
        idx += 1

plt.suptitle("Generated Fashion MNIST samples")
plt.tight_layout()
plt.show()
```

## Next steps

Some possible extensions:

* Swap Fashion MNIST for another grayscale dataset with the same resolution.
* Replace the DCGAN style architecture with a deeper model or a conditional GAN.
* Wrap training and evaluation into a script so that it can be orchestrated by tools like Tangle, Weights and Biases or custom schedulers.