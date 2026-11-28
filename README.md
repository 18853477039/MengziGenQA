# MengziGenQA

Generative question answering by fine-tuning [Mengzi-T5](https://huggingface.co/Langboat/mengzi-t5-base) (`Langboat/mengzi-t5-base`) on DuReaderQG.

## Task

Given a question and its context, generate the answer:

```
question: ... context: ...  ->  answer
```

## Project structure

| File | Purpose |
|---|---|
| `train.py` | Seq2Seq fine-tuning with `Trainer` (3 epochs, lr 2e-5, fp16) |
| `evaluate.py` | BLEU-1 … BLEU-4 evaluation with NLTK |
| `predict.py` | Answer generation (beam search) from a saved checkpoint |
| `plot_loss.py` | Training-loss curve |
| `requirements.txt` | Dependencies |

## Data

JSONL files with `question`, `context` and `answer` fields:

```json
{"question": "...", "context": "...", "answer": "..."}
```

The DuReaderQG dataset is not included in this repository; place the files under `./data/DuReaderQG/` (or update the paths in `train.py`) before training.

## Quick start

```bash
pip install -r requirements.txt

python train.py        # fine-tune; checkpoint saved to ./trained_model
python evaluate.py     # BLEU-1 ~ BLEU-4
python predict.py      # generate answers with ./trained_model
```

## Notes

- Uses the Hugging Face mirror `hf-mirror.com` by default; set `HTTP_PROXY` / `HTTPS_PROXY` in your environment if your network requires a proxy.
