import json
import re
from config import Paths, FeatureToggle
from src.prompt_generation.utils import get_image_inline_data, build_system_prompt

def build_user_parts(patient_json_str: str, mime_type: str = None, base64_data: str = None) -> list:

    user_parts = []

    if mime_type and base64_data:
        user_parts.append({
            "inlineData": {
                 "mimeType": mime_type,
                "data": base64_data
            }
        })
    
    if patient_json_str:
        user_parts.append({
            "text": patient_json_str
        })

    return user_parts

def build_gemini_request(system_prompt: str, user_parts: list) -> dict:
    
    return {
        "systemInstruction": {
            "parts": [
                {
                    "text": system_prompt
                }
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": user_parts
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "image_id": {
                        "type": "STRING",
                        "description": "Keep the original image_id here"
                    },
                    "top_30_diagnoses": {
                        "type": "ARRAY",
                        "description": "Exactly 30 candidate diagnoses ranked by probability.",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "rank": {"type": "INTEGER"},
                                "syndrome_name": {"type": "STRING"},
                                "omim_id": {"type": "STRING"}
                            },
                            "required": ["rank", "syndrome_name", "omim_id"]
                        }
                    }
                },
                "required": ["image_id", "top_30_diagnoses"]
            }
        }
    }

def create_gemini_jsonl():
    input_file = Paths.READY_FOR_LLM_JSONL
    output_file = Paths.BATCH_INPUT_GEMINI
    
    if not input_file.exists():
        print(f"❌ Error: Cannot find interim file {input_file}.")
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    missing_images = 0

    final_system_prompt = build_system_prompt()

    # ==========================================
    # Build Jsonl
    # ==========================================
    with open(input_file, "r", encoding="utf-8") as data_file, \
         open(output_file, "w", encoding="utf-8") as out_file:
         
        for line in data_file:
            patient_data = json.loads(line)
            raw_image_id = str(patient_data["image_id"]).strip()

            mime_type = None
            base64_data = None
            
            if FeatureToggle.INCLUDE_IMAGE:
                img_path = next(Paths.IMAGE_DIR.glob(f"{raw_image_id}*.jpg"), None)
                
                if img_path:
                    mime_type, base64_data = get_image_inline_data(str(img_path))
                else:
                    missing_images += 1

            patient_json_str = json.dumps(patient_data, ensure_ascii=False)
            user_parts = build_user_parts(patient_json_str, mime_type, base64_data)
            request_body = build_gemini_request(final_system_prompt, user_parts)
            
            safe_image_id = re.sub(r'[^a-zA-Z0-9_-]', '_', raw_image_id)
            batch_line = {
                "id": f"req_{safe_image_id[:50]}",
                "request": request_body
            }
            out_file.write(json.dumps(batch_line, ensure_ascii=False) + "\n")
            total_rows += 1

    print(f"Generated {total_rows} batch requests for Gemini.")
    if missing_images > 0:
        print(f"Warning: {missing_images} images were requested but not found in {Paths.IMAGE_DIR}")