# makemore

A character-level language model that generates new, name-like words, built from scratch in PyTorch. This project is my own implementation of the **bigram language model** from the first lecture of Andrej Karpathy's *makemore* series, written in two different ways.

Given a dataset of names (`names.txt`), the model learns which character tends to follow which, and then samples brand-new names that sound plausible but don't exist in the data.

## What's inside

The notebook (`makemore.ipynb`) walks through two approaches that arrive at essentially the same model:

### 1. Counting-based bigram model
- Builds the vocabulary: 26 letters plus a special `.` token that marks both the start and the end of a name (27 tokens total).
- Counts every character pair in the dataset into a `27 x 27` matrix `N`.
- Visualizes the bigram counts as a heatmap with `matplotlib`.
- Normalizes the counts into probabilities `P` (with add-one smoothing to avoid zero probabilities).
- Samples new names with `torch.multinomial`.
- Evaluates the model with the **average negative log-likelihood (NLL)** of the training set.

### 2. Neural network bigram model
- Encodes each input character as a one-hot vector.
- Uses a single linear layer (`27 x 27` weight matrix `W`) to produce logits, then applies softmax to get probabilities.
- Trains with **gradient descent** on the NLL loss using PyTorch autograd (`loss.backward()`).
- Verifies the autograd gradient against a hand-derived analytical gradient.
- Adds **L2 regularization** (weight decay), which is the gradient-based equivalent of the smoothing used in the counting approach.
- Samples names from the trained network.

The key takeaway: the trained neural network converges to the same probabilities as the count table, showing that both approaches model the same thing, with the network being the version that generalizes to larger architectures.

## Concepts covered

- Character-level language modeling
- Bigram statistics and probability tables
- Maximum likelihood and negative log-likelihood loss
- Model smoothing / regularization
- One-hot encoding, logits, softmax
- Gradient descent and automatic differentiation in PyTorch
- Sampling from a probability distribution

## Getting started

### Requirements
- Python 3.8+
- [PyTorch](https://pytorch.org/)
- matplotlib
- Jupyter

```bash
pip install torch matplotlib jupyter
```

### Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/makemore.git
   cd makemore
   ```
2. Download `names.txt` (one name per line) and place it in the project root. The dataset is not included in this repository; it comes from Andrej Karpathy's [makemore repository](https://github.com/karpathy/makemore/blob/master/names.txt):
   ```bash
   curl -O https://raw.githubusercontent.com/karpathy/makemore/master/names.txt
   ```
3. Launch Jupyter and open the notebook:
   ```bash
   jupyter notebook makemore.ipynb
   ```

## Project structure

```
makemore/
├── makemore.ipynb   # Main notebook
└── README.md
```

## Acknowledgements

The code in this notebook was written by me after studying Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) lecture on makemore. Thanks to him for the excellent teaching. The `names.txt` dataset comes from his [makemore](https://github.com/karpathy/makemore) repository.

## License

This project is released under the MIT License. See `LICENSE` for details.
