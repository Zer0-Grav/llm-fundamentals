## 01 - Bigram Model

This first implementation uses a simple "hello world" training dataset, a vocabulary of 8 tokens and 64 trainable parameters.

## Training Results

Experimented with increasing the number of training iterations:

| Training Iterations | Final Loss |
|--------------------:|-----------:|
| 1,000               | 0.4760     |
| 7,000               | 0.4690     |
| 20,000              | 0.4685     |

## Observations

- Increasing the number of training iterations resulted in diminishing returns.
- The model successfully learns relationships between consecutive characters but cannot reliably reproduce the original text because it only considers one character at a time.
- This illustrates why architectural improvements and context awareness are necessary, rather than simply increasing training duration.

## Environment

Training was performed locally on an older Dell laptop in WSL without a dedicated GPU. 

## Usage

Tested with Python 3.14 on WSL.

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the model:

```bash
python bigram_model.py
```
