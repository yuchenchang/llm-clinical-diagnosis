# LLM Clinical Diagnostic Pipeline


A command-line pipeline to generate and evaluate LLM-based diagnoses for genetic syndromes, using the OpenAI and Gemini Batch APIs.

Given facial images and/or clinical descriptions, the pipeline builds batch prompts, submits and tracks batch jobs, enforces structured JSON output, and scores the results against ground truth (Top-K accuracy).
It can also re-rank GestaltMatcher predictions with an LLM.

> **This repository contains no patient data, images, or model
> predictions.** The pipeline expects you to provide your own data in
> the format described below.

## Features
- Prompt building for text, image, or combined input
- Batch job submission and status tracking (OpenAI, Gemini)
- Structured JSON output (rank + OMIM ID)
- Cross-model comparison report

## Evaluation
Top-K accuracy: a case counts as correct if the true diagnosis appears among the model's top K ranked suggestions.

## 1. Data Setup

This repository contains no patient data, images, or predictions. The data can be requested via the research group.

Expected input:
- Images: `.jpg`, one file per case, in `data/raw/image/`
- GestaltMatcher output: `.json`, in `data/raw/GestaltMatcher-output/`
- Metadata: TSV/CSV, paths defined in `config.py`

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
