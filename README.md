# LLM Clinical Diagnostic Pipeline - Internal Handover

This project automates the generation and evaluation of LLM (OpenAI / Gemini) Batch API tasks for genetic syndrome diagnosis. To comply with data privacy regulations, real patient images and prediction data have been excluded from this repository.

## 1. Data Setup (Internal Use Only)

Please obtain the raw data archive (`raw_data.zip`) internally. Extract and place the files into their respective empty directories:

*   **Patient Facial Images**: Place in `data/raw/image/` (must be `.jpg` format).
*   **GestaltMatcher Predictions**: Place in `data/raw/GestaltMatcher-output/` (must be `.json` format).
*   **Other Metadata (TSV/CSV)**: Place according to the paths defined in `config.py`.

## 2. Configuration

All global variables, file paths, and model parameters are centrally managed in `config.py`. Before running the pipeline, ensure the paths defined in `class Paths` align with your local environment.

## 3. Workflow Commands

Execute the following four steps sequentially via `main.py`.

### Step 1: Build Prompts
Packages the data into JSONL files formatted for the Batch API.

⚠️ **Note**: You must provide at least one modality parameter: `--img` (images) or `--desc` (clinical descriptions).

```bash
# [Standard Diagnostic Task] 
python main.py build-prompts --provider openai gemini --desc --img

# [Re-ranking Task] Add the --gm flag to automatically merge GM data and switch the prompt
python main.py build-prompts --provider openai gemini --desc --img --gm
```

### Step 2: Submit Batch Jobs

Uploads the JSONL files and triggers the API. The system automatically records the returned Job IDs to `latest_job_ids.json`, eliminating the need to copy IDs manually for subsequent steps.

```bash
python main.py run-batch --provider openai gemini

```

### Step 3: Check Status

The script automatically reads the Job IDs from the log file and queries the server for their current status.
The batch results will be automatically downloaded if the batch status indicates finished.

```bash
python main.py check-status --provider openai gemini

```

*(To check historical tasks, you can manually override by appending `--job-id YOUR_ID`)*

⚠️ **Note**: When re-running experiments, please remember to manually move or delete the old generated JSONL files. This prevents the error in the code.

### Step 4: Analyze

Parses the prediction results, generating a wide-format evaluation report for cross-model comparison.

```bash
python main.py analyze --provider openai gemini gestalt

```


## 4. TODO
**Reasoning Output**: The feature requiring the LLM to output medical reasoning text (e.g., `adjustment_reasoning`) is currently disabled in this version. The JSON Schema is strictly locked to output only the ranks and OMIM IDs to ensure API stability and focus on the core re-ranking accuracy. This feature can be re-enabled in future iterations.
