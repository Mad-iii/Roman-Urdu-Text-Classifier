# Roman Urdu Sentiment Classifier

Classifies Roman Urdu (Urdu written in Latin script) messages as negative, neutral or positive.

## Results so far

Both rows use the same first 300 test messages.

| Approach | Macro F1 | p50 latency |
|---|---|---|
| TF-IDF (character n-grams) + logistic regression | 0.695 | about 1 ms |
| Few-shot LLM (gpt-oss-120b via Groq, 9 examples) | 0.715 | 272 ms |

On the full test set the TF-IDF baseline scores 0.655. The LLM was only run on the 300-message subset.

The LLM is slightly ahead on macro F1 and far slower. Training scripts for an encoder and a LoRA model are in `src/`, with no results reported yet.

## Method

- Texts are deduplicated (case and whitespace normalised) before splitting, so repeats cannot leak into the test set.
- Stratified 80/10/10 split, seed 42.

## Run

```bash
pip install scikit-learn pandas openai numpy
python src/baseline.py                              # TF-IDF, full test set
python src/baseline_subset.py                       # TF-IDF, first 300 rows
LLM_API_KEY=your_key N=300 python src/llm_prompt.py # few-shot LLM
```
