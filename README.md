# Roman Urdu Sentiment Classifier

Classifies Roman Urdu (Urdu written in Latin script) messages as negative, neutral or positive, and compares a classical baseline with a few-shot LLM using confidence intervals instead of single numbers.

## Results

Full test set, 1,952 messages (neutral 44%, positive 30%, negative 26% of the data). Intervals are 95% bootstrap intervals on macro F1.

| Model | Macro F1 | 95% CI | p50 latency |
|---|---|---|---|
| TF-IDF char n-grams + logistic regression | 0.655 | 0.635 to 0.676 | about 1 ms |
| TF-IDF char + word n-grams + calibrated linear SVC | 0.663 | 0.641 to 0.685 | about 3 ms |

The second model was picked on the validation split out of four configurations (`results/tfidf_search.json`) and scored on the test set once. It is 0.007 ahead of the first, and a paired bootstrap on the same test messages gives a 95% interval of -0.008 to +0.023. **That gap is not distinguishable from noise.** Latencies depend on the machine; the committed JSON was recorded on different hardware from the one used for the rerun.

Per class for the served model (calibrated SVC):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.661 | 0.573 | 0.614 | 524 |
| neutral | 0.673 | 0.780 | 0.723 | 845 |
| positive | 0.692 | 0.616 | 0.652 | 583 |

Most errors are neutral confused with the two polar classes; the full matrix is in `results/tfidf_charword_svc.json`.

### LLM comparison, with a caveat

A few-shot LLM (gpt-oss-120b via Groq, 9 examples) scored 0.715 macro F1 at about 272 ms per message, against 0.695 for the TF-IDF baseline on the same first 300 test messages. **The LLM was only ever run on that 300-message sample.** The sample is small: the baseline's 95% interval on it is 0.639 to 0.750, which contains the LLM's score, and the baseline moves from 0.695 on the sample to 0.655 on the full set. So the data does not show that the LLM is better, only that it is much slower. `src/llm_prompt.py` now saves per-message predictions so the run can be repeated on the full set and compared with `src/compare.py`.

Encoder and LoRA training scripts (`src/train_encoder.py`, `src/train_lora.py`) exist but have no reported results.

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
- Accuracy around 0.66 macro F1 means roughly one message in three is misclassified; don't use it for decisions about individual people.
