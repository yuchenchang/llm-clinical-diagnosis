import json
import pandas as pd
from pathlib import Path
import re
import ast

def process_and_evaluate_gestalt_predictions(input_dir: Path, ground_truth_tsv: Path, output_csv: Path):
    rows = []
    error_count = 0
    valid_count = 0
    
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    stats_csv = output_csv.parent / "gestalt_top_k_accuracy_stats.csv"
    
    for json_path in input_dir.rglob("*.json"):
        match = re.search(r'(\d+)', json_path.stem)
        image_id = match.group(1) if match else json_path.stem
        
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
                raw_syndromes = data.get("suggested_syndromes_list", [])
                if not raw_syndromes:
                    continue
                
                for idx, synd in enumerate(raw_syndromes[:30], start=1):
                    rows.append({
                        "image_id": str(image_id),
                        "rank": idx,
                        "syndrome_id": str(synd.get("omim_id", "")),
                        "syndrome_name": synd.get("syndrome_name", "")
                    })
                valid_count += 1
                
        except Exception as e:
            error_count += 1
            print(f"Fail reading file {json_path.name}: {e}")

    if not rows:
        print("Cannot find the path.")
        return

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"Successfully parsed {valid_count} JSON File (Error: {error_count}). Saved to {output_csv}")

    if not ground_truth_tsv.exists():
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

    print(f"\nGestaltMatcher Top-30 Accuracy  (Total Images: {total_images}):")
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

    pd.DataFrame(stats_rows).to_csv(stats_csv, index=False, encoding="utf-8-sig")
    print(f"Saved to: {stats_csv}")