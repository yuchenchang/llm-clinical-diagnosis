import json
import pandas as pd
from pathlib import Path
import re
import ast

def process_and_evaluate_openai_predictions(input_jsonl: Path, ground_truth_tsv: Path, output_csv: Path):
    rows = []
    error_rows = []
    error_count = 0
    
    # ==========================================
    # 1. Parse OpenAI API JSONL
    # ==========================================
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            text_content = ""
            
            try:
                body = item.get("response", {}).get("body", {})
                
                # Chat Completion
                if "choices" in body:
                    text_content = body["choices"][0].get("message", {}).get("content", "")
                
                # O-series Batch API
                elif "output" in body:
                    for out in body["output"]:
                        if out.get("type") == "message":
                            contents = out.get("content", [])
                            for c in contents:
                                if c.get("type") == "output_text" or "text" in c:
                                    text_content = c.get("text", "")
                                    break
                
                if not text_content:
                    continue
                
                # 強化版 JSON 字串擷取：直接鎖定第一對與最後一對大括號
                text_content = text_content.strip()
                start_idx = text_content.find('{')
                end_idx = text_content.rfind('}')
                
                if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
                    text_content = text_content[start_idx:end_idx+1]
                
                parsed_data = json.loads(text_content)
                image_id = parsed_data.get("image_id")
                
                # ======== Extract top_30_diagnoses ========
                top_30_diagnoses = parsed_data.get("top_30_diagnoses", [])
                
                for rank_item in top_30_diagnoses:
                    raw_omim = str(rank_item.get("omim_id", ""))
                    cleaned_omim = re.sub(r'\D', '', raw_omim)
                    
                    rows.append({
                        "image_id": str(image_id),
                        "rank": rank_item.get("rank"),
                        "syndrome_id": cleaned_omim,
                        "syndrome_name": rank_item.get("syndrome_name")
                    })
            
            except Exception as e:
                error_count += 1
                print(f"JSON parsing error: {e}")
                
                image_id_match = re.search(r'"image_id"\s*:\s*"?(\d+)"?', text_content)
                failed_image_id = image_id_match.group(1) if image_id_match else item.get("custom_id", "Unknown")
                
                error_rows.append({
                    "image_id": failed_image_id,
                    "error_message": str(e),
                    "raw_llm_output": text_content
                })

    if not rows:
        print("CRITICAL ERROR: No prediction results were parsed at all. Please check the error log.")
        if error_rows:
            error_csv_path = output_csv.parent / "openai_parsing_errors_v4_log.csv"
            pd.DataFrame(error_rows).to_csv(error_csv_path, index=False, encoding="utf-8-sig")
            print(f"Error log saved to: {error_csv_path}")
        return

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"Successfully parsed {len(pred_df)} rows. (Errors: {error_count}). Saved to {output_csv}")

    if error_rows:
        error_df = pd.DataFrame(error_rows)
        error_csv_path = output_csv.parent / "openai_parsing_errors_v4_log.csv"
        error_df.to_csv(error_csv_path, index=False, encoding="utf-8-sig")
        print(f"Found {len(error_rows)} errors. Error log saved to: {error_csv_path}")

    # ==========================================
    # 2. Top-K Accuracy Evaluation
    # ==========================================
    if not ground_truth_tsv.exists():
        print(f"Ground Truth file not found: {ground_truth_tsv}")
        return

    gt_df = pd.read_csv(ground_truth_tsv, sep='\t')
    
    gt_df['image_ids'] = gt_df['image_ids'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    gt_exploded = gt_df.explode('image_ids')
    
    gt_exploded = gt_exploded.rename(columns={'image_ids': 'image_id_gt', 'OMIM': 'syndrome_id_gt'})
    gt_exploded['image_id_gt'] = gt_exploded['image_id_gt'].astype(str).str.replace(r'\.0$', '', regex=True)
    gt_exploded['syndrome_id_gt'] = gt_exploded['syndrome_id_gt'].astype(str).str.replace(r'\.0$', '', regex=True)

    merged_df = pred_df.merge(
        gt_exploded[['image_id_gt', 'syndrome_id_gt']], 
        left_on='image_id', 
        right_on='image_id_gt',
        how='left'
    )
    
    merged_df['is_correct'] = merged_df['syndrome_id'] == merged_df['syndrome_id_gt']

    top_k_list = [1, 3, 5, 10, 30]
    total_images = merged_df['image_id'].nunique()
    stats_rows = []

    print(f"\nOpenAI Top-K Accuracy (Total Images: {total_images}):")
    for k in top_k_list:
        top_k_df = merged_df[merged_df['rank'] <= k]
        hits = top_k_df.groupby('image_id')['is_correct'].any().sum()
        accuracy = hits / total_images if total_images > 0 else 0
        
        print(f" - Top-{k:<2} Accuracy: {accuracy:.1%}")
        
        stats_rows.append({
            "Top-K": f"Top-{k}",
            "Hits": hits,
            "Total_Images": total_images,
            "Accuracy": f"{accuracy:.1%}"
        })

    stats_csv = output_csv.parent / "openai_top_k_accuracy_stats_v4.csv"
    pd.DataFrame(stats_rows).to_csv(stats_csv, index=False, encoding="utf-8-sig")
    print(f"Stats saved to: {stats_csv}")