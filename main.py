import argparse
import sys
from pathlib import Path
from config import FeatureToggle, Paths, Models
from src.prompt_generation.data_merger import merge_and_prepare_data
from src.prompt_generation.utils import save_job_id, get_latest_job_id

def generate_prompts(provider: str, include_gm: bool, include_desc: bool, include_img: bool, include_list: bool):
    print("1. Packaging data and generating prompts...")

    FeatureToggle.INCLUDE_CANDIDATE_LIST = include_list
    FeatureToggle.INCLUDE_GM_PREDICTION = include_gm
    FeatureToggle.INCLUDE_PATIENT_DESC = include_desc
    FeatureToggle.INCLUDE_IMAGE = include_img
    
    merge_and_prepare_data()
    
    if provider == "openai":
        from src.prompt_generation.build_openai_jsonl import create_openai_jsonl
        print(" -> Executing OpenAI JSONL builder...")
        create_openai_jsonl()
        
    elif provider == "gemini":
        from src.prompt_generation.build_gemini_jsonl import create_gemini_jsonl
        print(" -> Executing Gemini JSONL builder...")
        create_gemini_jsonl()
        
    print(f" -> Successfully generated batch request JSONL for {provider.upper()}!")

def submit_batch(provider: str):
    print("2. Submitting batch job to the API...")
    
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        input_path = Paths.BATCH_INPUT_OPENAI
        
        batch_input_file = client.files.create(file=open(input_path, "rb"), purpose="batch")
        batch_job = client.batches.create(
            input_file_id=batch_input_file.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"job_name": f"batch_{Models.OPENAI_MODEL}"}
        )
        print(f" -> Job ID: {batch_job.id}")
        save_job_id("openai", batch_job.id)
        
    elif provider == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client()
        input_path = Paths.BATCH_INPUT_GEMINI
        
        uploaded_file = client.files.upload(
            file=str(input_path),
            config=types.UploadFileConfig(display_name='gemini_batch_input', mime_type='application/jsonl')
        )
        file_batch_job = client.batches.create(
            model=Models.GEMINI_MODEL,
            src=uploaded_file.name,
            config={'display_name': f"batch_{Models.GEMINI_MODEL}"}
        )
        print(f" -> Job ID: {file_batch_job.name}")
        save_job_id("gemini", file_batch_job.name)
        
def check_status_and_download(provider: str, job_id: str):
    print(f"3. Checking task status for {provider.upper()} (Job ID: {job_id})...")
    
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI()
        batch_job = client.batches.retrieve(job_id)
        print(f" -> Current status: {batch_job.status}")
        
        if batch_job.status == "completed":
            if Paths.OPENAI_RESULTS.exists():
                print(" -> Result file already exists locally. Skipping download.")
            else:
                print(" -> Task completed! Downloading results...")
                file_response = client.files.content(batch_job.output_file_id)
                Paths.OPENAI_RESULTS.parent.mkdir(parents=True, exist_ok=True)
                with open(Paths.OPENAI_RESULTS, "wb") as f:
                    f.write(file_response.content)
                print(f" -> Successfully saved to {Paths.OPENAI_RESULTS}")
            
    elif provider == "gemini":
        from google import genai
        client = genai.Client()
        batch_job = client.batches.get(name=job_id)
        status_name = batch_job.state.name
        print(f" -> Current status: {status_name}")
        
        if status_name == "JOB_STATE_SUCCEEDED":
            if Paths.GEMINI_RESULTS.exists():
                 print(" -> Result file already exists locally. Skipping download.")
            else:
                print(" -> Task completed! Downloading results...")
                file_content_bytes = client.files.download(file=batch_job.dest.file_name)
                Paths.GEMINI_RESULTS.parent.mkdir(parents=True, exist_ok=True)
                with open(Paths.GEMINI_RESULTS, "wb") as f:
                    f.write(file_content_bytes)
                print(f" -> Successfully saved to {Paths.GEMINI_RESULTS}")

def evaluate(provider: str):
    print(f"4. Executing local analysis for {provider.upper()}...")
    
    if provider == "openai":
        if not Paths.OPENAI_RESULTS.exists():
            print(" -> Error: Result file not found. Please run 'check-status' first to download it.")
            return
            
        from src.inf_extraction.openai_evaluation import process_and_evaluate_openai_predictions
        process_and_evaluate_openai_predictions(Paths.OPENAI_RESULTS, Paths.GMDB_SYNDROMES_TSV, Paths.PARSED_OPENAI_CSV)
        print(" -> Evaluation completed for OpenAI.")
        
    elif provider == "gemini":
        if not Paths.GEMINI_RESULTS.exists():
            print(" -> Error: Result file not found. Please run 'check-status' first to download it.")
            return
            
        from src.inf_extraction.gemini_evaluation import process_and_evaluate_gemini_predictions
        process_and_evaluate_gemini_predictions(Paths.GEMINI_RESULTS, Paths.GMDB_SYNDROMES_TSV, Paths.PARSED_GEMINI_CSV)
        print(" -> Evaluation completed for Gemini.")

    elif provider == "gestalt":
        if not Paths.GM_ARC_OUTPUT_DIR.exists():
            print(f" -> Error: Gestalt output directory not found at {Paths.GM_ARC_OUTPUT_DIR}.")
            return
            
        from src.inf_extraction.gestalt_evaluation import process_and_evaluate_gestalt_predictions
        process_and_evaluate_gestalt_predictions(Paths.GM_ARC_OUTPUT_DIR, Paths.GMDB_SYNDROMES_TSV, Paths.PARSED_GESTALT_CSV)
        print(" -> Evaluation completed for Gestalt.")



def main():
    parser = argparse.ArgumentParser(description="LLM Clinical Diagnostic Automation Workflow")
    subparsers = parser.add_subparsers(dest="command", help="Available sub-commands")

    SUPPORTED_MODELS = ["openai", "gemini", "gestalt"]

    # 1. build-prompts
    prompt_parser = subparsers.add_parser("build-prompts", help="Package data and generate JSONL")
    prompt_parser.add_argument("--provider", nargs="+", choices=SUPPORTED_MODELS, required=True, help="e.g. --provider openai gemini")
    prompt_parser.add_argument("--gm", action="store_true")
    prompt_parser.add_argument("--desc", action="store_true")
    prompt_parser.add_argument("--img", action="store_true")
    prompt_parser.add_argument("--list", action="store_true")

    # 2. run-batch
    run_parser = subparsers.add_parser("run-batch", help="Upload JSONL and execute batch inference")
    run_parser.add_argument("--provider", nargs="+", choices=SUPPORTED_MODELS, required=True)

    # 3. check-status
    status_parser = subparsers.add_parser("check-status", help="Check the progress status and download jsonl")
    status_parser.add_argument("--provider", nargs="+", choices=SUPPORTED_MODELS, required=True)
    status_parser.add_argument("--job-id", nargs="*", help="Optional: List of Job IDs. If omitted, uses the latest submitted jobs.")

    # 4. analyze
    analyze_parser = subparsers.add_parser("analyze", help="Generate report, and create wide format")
    analyze_parser.add_argument("--provider", nargs="+", choices=SUPPORTED_MODELS, required=True)

    args = parser.parse_args()

    if args.command == "build-prompts":
        if not args.img and not args.desc:
            parser.error("At least one of --img or --desc should be provided to build prompts.")

        for prov in set(args.provider): # 使用 set 去重複
            generate_prompts(prov, args.gm, args.desc, args.img, args.list)
            
    elif args.command == "run-batch":
        for prov in set(args.provider):
            submit_batch(prov)
            
    elif args.command == "check-status":
        final_job_ids = []
        if not args.job_id:
            for prov in args.provider:
                latest_id = get_latest_job_id(prov)
                if not latest_id:
                    print(f"Error: No auto-saved Job ID for {prov}.")
                    sys.exit(1)
                final_job_ids.append(latest_id)
        else:
            if len(args.provider) != len(args.job_id):
                print("Error: The number of --provider must match the number of --job-id provided.")
                sys.exit(1)
            final_job_ids = args.job_id
            
        for prov, jid in zip(args.provider, final_job_ids):
            check_status_and_download(prov, jid)

    elif args.command == "analyze":
        for prov in set(args.provider):
            evaluate(prov)
            
        print("5. Generating cross-model wide format report...")
        try:
            from src.inf_extraction.wide_format import generate_wide_rank_details
                
            generate_wide_rank_details(
                openai_csv=Paths.PARSED_OPENAI_CSV, 
                gemini_csv=Paths.PARSED_GEMINI_CSV,
                gestalt_csv=Paths.PARSED_GESTALT_CSV,
                gt_tsv=Paths.GMDB_SYNDROMES_TSV, 
                output_csv=Paths.WIDE_FORMAT
            )
        except Exception as e:
            print(f" -> Error generating wide format: {e}")
                
    else:
        parser.print_help()

if __name__ == "__main__":
    main()