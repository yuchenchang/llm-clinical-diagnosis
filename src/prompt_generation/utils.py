import csv
import base64
import mimetypes
import json
from pathlib import Path
from config import Paths, FeatureToggle

def get_image_inline_data(image_path: str) -> tuple:

    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is None:
        mime_type = "image/jpeg"
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    return mime_type, image_base64



def read_candidate_disease_list(tsv_path: str) -> str:

    prompt_prefix = """IMPORTANT: You MUST ONLY select your diagnoses from the provided "Candidate Disease List" below. Do not invent or suggest diseases outside of this list.
---
Candidate Disease List:
"""
    content_lines = [prompt_prefix]
    
    with open(tsv_path, "r", encoding="utf-8-sig", newline="") as tsvfile:
        reader = csv.reader(tsvfile, delimiter='\t')
        next(reader, None) 

        for row in reader:
            if len(row) >= 2:
                syndrome_id = row[0].strip()
                syndrome_name = row[1].strip()
                omim_id = row[-1].strip()
                if syndrome_id and syndrome_name:
                    content_lines.append(f"#{omim_id}:{syndrome_name}- {syndrome_id}\n")

    return "".join(content_lines)

def build_system_prompt() -> str:
    
    if FeatureToggle.INCLUDE_GM_PREDICTION:
        system_prompt = FeatureToggle.SYSTEM_PROMPT_WITH_GM
    else:
        system_prompt = FeatureToggle.SYSTEM_PROMPT

        if FeatureToggle.INCLUDE_CANDIDATE_LIST:
                candidate_list_text = read_candidate_disease_list(Paths.GMDB_SYNDROMES_TSV)
                system_prompt += f"\n\n{candidate_list_text}"

    return system_prompt



JOB_REGISTRY_FILE = Path("batch_history.json")

def save_job_id(provider: str, job_id: str):
    history = {}
    if JOB_REGISTRY_FILE.exists():
        with open(JOB_REGISTRY_FILE, "r") as f:
            history = json.load(f)
            
    history[provider] = job_id # 覆蓋該模型最後一次的 ID
    
    with open(JOB_REGISTRY_FILE, "w") as f:
        json.dump(history, f, indent=4)
    print(f" -> 📝 Job ID automatically saved to registry for {provider}.")


def get_latest_job_id(provider: str) -> str:
    if not JOB_REGISTRY_FILE.exists():
        return None
    with open(JOB_REGISTRY_FILE, "r") as f:
        history = json.load(f)
    return history.get(provider)