## SolidiScan AI

SolidiScan AI is a lightweight Streamlit interface that classifies Solidity smart contracts into the most common vulnerability families (reentrancy, access control, unchecked external calls, arithmetic, and denial-of-service). The classifier is fine-tuned on the SmartBugs Curated dataset and optionally augments its findings with an OpenAI-powered explanation.

### Features

- Upload any `.sol` contract and receive an instant vulnerability prediction with probability distribution.
- Trigger an “Explain this issue” button to ask the OpenAI API for a contextual summary of why the contract looks risky.
- Optional sample contracts under `samples/` make it easy to demo each category.

### Prerequisites

1. **Python** 3.9+ (the repo was tested on Python 3.9).
2. **Virtual environment** (recommended): `python -m venv myenv && myenv\Scripts\activate` (Windows) or `python -m venv myenv && source myenv/bin/activate` (macOS/Linux).
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Optional OpenAI access** – add `OPENAI_API_KEY` to a `.env` file if you want AI explanations:
   ```
   OPENAI_API_KEY=sk-...
   ```

### Dataset

- The repository includes `dataset/train.csv` and `dataset/val.csv`, generated exclusively from the SmartBugs Curated contracts filtered to the five supported labels.
- To refresh them manually:
  1. Clone `https://github.com/smartbugs/smartbugs-curated`.
  2. Run a short script (see `dataset/README.md` or inline code comments) to extract only the desired SWC categories and rebuild the CSV splits.

### Training the classifier

1. Fine-tune DistilBERT on the current dataset:
   ```bash
   python train_classifier.py
   ```
   The script logs validation accuracy/macro-F1 and writes the best weights to `model_out/final/`.
2. Once training finishes, restart the Streamlit app so the new weights are loaded.

### Running the Streamlit UI

```bash
streamlit run app.py
```

Upload a `.sol` file, view the classifier’s top predictions, and optionally click “Explain this issue with AI” (requires `OPENAI_API_KEY`).

### Sample contracts

The `samples/` directory contains intentionally vulnerable Solidity files (one per class). Use them to validate the pipeline or demonstrate each vulnerability type.

### Disclaimer

SolidiScan AI is an educational support tool; always perform professional smart contract audits before deploying to production.
