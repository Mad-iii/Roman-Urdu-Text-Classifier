# Roman Urdu Sentiment Classifier

Classifies Roman Urdu (Urdu written in Latin script) messages as negative, neutral or positive, and compares a classical baseline with a few-shot LLM using confidence intervals instead of single numbers.

## Results

Full test set, 1,952 messages (neutral 44%, positive 30%, negative 26% of the data). Intervals are 95% bootstrap intervals on macro F1.

| Model | Macro F1 | 95% CI | p50 latency | Model size |
|---|---|---|---|---|
| TF-IDF char n-grams + logistic regression (original baseline) | 0.655 | 0.635 to 0.676 | about 1 ms | n/a |
| TF-IDF char + word n-grams + calibrated SVC (3 models) | 0.663 | 0.641 to 0.685 | about 2.4 ms | 8.9 MB |
| **Normalised text + char 1-6 / word 1-2 + one SVC (served)** | **0.676** | 0.655 to 0.697 | **about 1.0 ms** | **5.1 MB** |

The served model was picked on the validation split out of five configurations (`results/tfidf_search.json`) and scored on the test set once. Paired bootstrap on the same test messages: it is ahead of the original baseline by 0.020 (95% CI 0.007 to 0.035) and of the previous SVC by 0.013 (0.003 to 0.024), so both gaps are real, though small. What changed: text is lowercased with stretched letters collapsed ("pyaaaara" to "pyaara") and URLs and @mentions masked; character n-grams go from 2-5 to 1-6; and one LinearSVC with a fitted temperature replaces three calibrated ones, which roughly halves latency and model size and gives slightly better-calibrated confidences (expected calibration error 0.043 against 0.053 on validation).

Latencies depend on the machine. Accuracy has plateaued for classical models: other C values, NB-SVM, SGD and minimum-frequency settings all landed within about 0.005 of each other on validation. A larger gain would need a fine-tuned transformer, which needs a GPU and was not run.

Per class for the served model:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.640 | 0.632 | 0.636 | 524 |
| neutral | 0.707 | 0.741 | 0.724 | 845 |
| positive | 0.687 | 0.648 | 0.667 | 583 |

Most errors are neutral confused with the two polar classes; the full matrix is in `results/tfidf_norm_svc.json`.

### LLM comparison, with a caveat

A few-shot LLM (gpt-oss-120b via Groq, 9 examples) scored 0.715 macro F1 at about 272 ms per message, against 0.695 for the TF-IDF baseline on the same first 300 test messages. **The LLM was only ever run on that 300-message sample.** The sample is small: the original baseline's 95% interval on it is 0.639 to 0.750, which contains the LLM's score, and the baseline moves from 0.695 on the sample to 0.655 on the full set. So the data does not show that the LLM is better, only that it is much slower. `src/llm_prompt.py` now saves per-message predictions so the run can be repeated on the full set and compared with `src/compare.py`.

Encoder and LoRA training scripts (`src/train_encoder.py`, `src/train_lora.py`) exist but have no reported results.

## Pipeline

```mermaid
flowchart LR
    R[20,229 raw messages] --> D[Remove duplicates]
    D --> S[Split 80 / 10 / 10]
    S --> T[Train five configurations]
    T --> V[Pick the best<br/>on validation]
    V --> E[Score once on the test set<br/>with bootstrap intervals]
    V --> A[FastAPI service]
    S -. first 300 test messages .-> L[Few-shot LLM comparison]
```

## Method

- Texts are deduplicated (case and whitespace normalised) before splitting, so repeats cannot leak into the test set. Split is stratified 80/10/10 with seed 42 (15,614 / 1,952 / 1,952 from 20,229 raw messages).
- Model selection uses the validation split only; the test set is scored once per reported model.
- Intervals come from resampling test messages with replacement; the model comparison resamples the same messages for both models (paired).

## Serve

```bash
pip install -r requirements.txt
python src/train_baseline.py          # writes models/tfidf.joblib (picks the config in results/tfidf_search.json)
uvicorn app:app --app-dir src --port 8000

curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"texts": ["Bohat acha experience tha", "Bakwas service"]}'
```

`POST /predict` takes 1 to 64 non-empty texts of up to 2,000 characters and returns a label and confidence for each. `GET /health` names the backend in use. Set `MODEL_DIR` to a saved transformer to serve that instead (needs `requirements-transformer.txt` and torch).

Docker: `docker compose up --build` trains the TF-IDF model inside the image. Not tested in this repo's CI.

## Reproduce

```bash
pip install -r requirements-dev.txt
python src/baseline.py                  # reference model, writes results/tfidf_lr.json
python src/baseline_search.py           # validation search, then one test scoring
python src/compare.py results/tfidf_lr_predictions.csv results/tfidf_charword_svc_predictions.csv
LLM_API_KEY=your_key N=300 python src/llm_prompt.py
python -m pytest
```

Run scripts from the repository root.

## Limits

- Where the labels came from is not documented in this repository.
- Accuracy of about 0.68 means roughly one message in three is misclassified; don't use it for decisions about individual people.

## License

The code is MIT, see [LICENSE](LICENSE). The licence does not cover the messages in `data/`, because their original source is not documented.
