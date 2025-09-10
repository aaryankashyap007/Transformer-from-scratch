Of course\! Here is a detailed README.md file generated based on the provided assignment details and Python code.

-----

# Assignment 1: Transformer from Scratch

This project is an implementation of the Transformer architecture from scratch using PyTorch, as detailed in the paper ["Attention is All You Need"](https://arxiv.org/abs/1706.03762) by Vaswani et al. The model is designed for the task of machine translation, specifically for translating from Finnish to English.

The implementation avoids using high-level, pre-built PyTorch modules for the core Transformer components like `nn.TransformerEncoderLayer`, `nn.TransformerDecoder`, or `nn.MultiheadAttention`, adhering to the assignment's requirement to build these parts from the ground up.

-----

## ✨ Features

This implementation includes all the core requirements of the assignment:

  * **Complete Encoder-Decoder Architecture**: A full Transformer model with an encoder stack and a decoder stack, built from basic PyTorch modules.
  * **Custom Multi-Head Attention**: A custom `MultiHeadAttention` module that forms the backbone of both the encoder and decoder layers.
  * **Switchable Positional Encodings**: The model supports two distinct positional encoding strategies, which can be easily switched via command-line arguments.
      * **Rotary Positional Embeddings (RoPE)**.
      * **Relative Position Bias (RPB)**.
  * **Multiple Decoding Strategies**: The inference script supports three different decoding algorithms for generating translations.
      * **Greedy Decoding**: Selects the token with the highest probability at each step.
      * **Beam Search**: Maintains a "beam" of the top-B most likely sequences to find a more optimal translation.
      * **Top-k Sampling**: Samples the next token from the top-k most probable candidates, introducing randomness.
  * **Complete Training and Evaluation Pipeline**:
      * Full training loop with teacher forcing.
      * Model checkpointing to save the best and latest models.
      * Generation of training/validation loss curves.
      * Evaluation on a test set using the BLEU metric.

-----

## 📂 File Structure

The project is organized into several Python scripts as required by the assignment deliverables.

```
.
├── checkpoints_rope/        # Directory to save RoPE model checkpoints
├── checkpoints_rpb/         # Directory to save RPB model checkpoints
├── bleu_results/            # Directory to save BLEU score text files
├── data/                    # Directory for training/validation/test data
│   ├── train.fi
│   └── train.en
├── encoder.py               # Implementation of the Transformer Encoder stack.
├── decoder.py               # Implementation of the Transformer Decoder stack. 
├── train.py                 # Main script for training the model.
├── test.py                  # Script for evaluating a trained model. 
├── utils.py                 # Helper functions, classes, and modules (e.g., Attention, RoPE, RPB, data processing)
├── report.pdf               # Detailed analysis, results, and observations.
└── README.md                # This file.
```

-----

## 🚀 Getting Started

Follow these steps to set up your environment and run the code.

### 1\. Prerequisites

  * Python 3.8 or higher
  * PyTorch
  * NLTK
  * Matplotlib

Next, it's recommended to create a virtual environment to manage dependencies:

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

Install the required libraries:

```bash
pip install torch nltk matplotlib
```

### 2\. Dataset

This project uses a parallel corpus of Finnish-English sentences.

1.  Download the dataset as specified in the assignment.
2.  Create a `data/` directory in the project's root.
3.  Place the source (Finnish) and target (English) files into the `data/` directory. For example: `data/train.fi` and `data/train.en`.

-----

## ⚙️ How to Run

### Training the Model

The `train.py` script is used to train the Transformer. You can select the positional encoding strategy using the `--use_rope` or `--use_rpb` flags.

**Example 1: Train a model using Rotary Positional Embeddings (RoPE)**

```bash
python train.py \
    --src_file data/train.fi \
    --tgt_file data/train.en \
    --use_rope \
    --epochs 20 \
    --batch_size 32 \
    --d_model 512 \
    --num_layers 6 \
    --num_heads 8 \
    --d_ff 2048
```

This command will train a model with RoPE, save checkpoints to `checkpoints_rope/model_rope/`, and generate a loss curve plot in the same directory.

**Example 2: Train a model using Relative Position Bias (RPB)**

```bash
python train.py \
    --src_file data/train.fi \
    --tgt_file data/train.en \
    --use_rpb \
    --epochs 20 \
    --batch_size 32
```

This command will train a model with RPB and save checkpoints to `checkpoints_rpb/model_rpb/`.

**Resuming Training**
You can resume training from a saved checkpoint using the `--resume` flag:

```bash
python train.py --resume checkpoints_rope/model_rope/last_model.pt --epochs 10
```

### Evaluating the Model

The `test.py` script is used to evaluate a trained model on the test set. It interactively prompts you to select the model checkpoint and decoding strategy.

**How to run:**

1.  Execute the script from your terminal:
    ```bash
    python test.py
    ```
2.  **Choose Checkpoint Type**: The script will ask you to choose between `RoPE` and `RPB` models. This determines which checkpoint directory (`checkpoints_rope` or `checkpoints_rpb`) to load from.
    ```
    Choose checkpoint type:
    1. RoPE
    2. RPB
    Enter choice [1/2]: 1
    ```
3.  **Set Sample Limit**: Specify how many sentences from the test set you want to evaluate. You can enter a number (e.g., `100`) or `all`.
    ```
    Test set has 1370 sentences. How many to evaluate? (e.g. 50, or 'all'): 100
    ```
4.  **Choose Decoding Strategy**: Select one of the three implemented decoding methods.
    ```
    Choose decoding strategy:
    1. Greedy
    2. Beam Search
    3. Top-k Sampling
    Enter choice [1/2/3]: 2
    ```

The script will then run the evaluation and print the BLEU-1, BLEU-2, BLEU-3, and BLEU-4 scores. The results will also be saved to a `.txt` file in the `bleu_results/` directory.

-----

## 🔗 Pretrained Models

The pretrained models (`.pt` files) for both the RoPE and RPB configurations can be downloaded from the following link. Place the checkpoint files in their respective directories (`checkpoints_rope/model_rope/best_model.pt` and `checkpoints_rpb/model_rpb/best_model.pt`) to run evaluation.

**[Link to Pretrained Models]** (\<- *Replace this with your Google Drive, Dropbox, or other link*)

-----

## 📈 Report and Analysis

A detailed comparative analysis of the models and decoding strategies can be found in `report.pdf`. The report includes:

  * A comparison of BLEU scores for all configurations and decoding strategies.
  * Analysis of how different decoding methods impact translation quality.
  * A plot comparing the convergence speed (training loss vs. epochs) of the RoPE and RPB models.

#### Link to entire assignment with pertrained files:
https://drive.google.com/drive/folders/1wjxdpqeN6GsGivQVj0vuGLudaw0C_HZr?usp=drive_link
