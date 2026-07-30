import json
import pandas as pd
from config import Paths, FeatureToggle

# Mapping TSV columns to JSON keys
TSV_COLUMN_MAPPING = {
    "present_features": "HPO list",
    "gender": "patient_gender",
    "ethnicity": "ethnicity",
    "ethnicity_note": "ethnicity_note"
}
TSV_IMAGE_ID_COL = "image_id"

def build_tsv_lookup_dict(tsv_path):
        
    df_tsv = pd.read_csv(tsv_path, sep="\t", dtype={TSV_IMAGE_ID_COL: str})
    lookup_dict = {}
    
    for _, row in df_tsv.iterrows():
        img_id = str(row.get(TSV_IMAGE_ID_COL)).strip()
        extracted_data = {}
        
        for tsv_col, json_key in TSV_COLUMN_MAPPING.items():
            val = row.get(tsv_col)
            extracted_data[json_key] = None if pd.isna(val) else val
            

        years = row.get("age_year")
        months = row.get("age_month")
        note = row.get("age_note")
        
        y_str = f"{int(float(years))}y" if pd.notna(years) and str(years).strip() != "" else ""
        m_str = f"{int(float(months))}m" if pd.notna(months) and str(months).strip() != "" else ""
        n_str = f"{str(note)}" if pd.notna(note) and str(note).strip() != "" else ""
        
        combined_age = f"{y_str}{m_str}{n_str}"
        extracted_data["age"] = combined_age if combined_age else None
        
        lookup_dict[img_id] = extracted_data
        
    return lookup_dict

def merge_and_prepare_data():
    

    tsv_lookup = build_tsv_lookup_dict(Paths.IMAGE_METADATA_TSV)
    

    df_test = pd.read_csv(Paths.TEST_SET_CSV)
    
    target_image_ids = df_test.iloc[:, 0].astype(str).str.strip().tolist()
    base_records = {}
    
    for img_id in target_image_ids:
        if img_id in tsv_lookup:
            tsv_data = tsv_lookup[img_id]
            
            has_valid_data = any(
                v is not None and 
                (not isinstance(v, str) or v.strip() != "") and 
                (not isinstance(v, list) or len(v) > 0) 
                for v in tsv_data.values()
            )
            
            if has_valid_data:
                base_records[img_id] = tsv_data
            else:
                print(f" -> [Skip] {img_id}: Patient's description data is empty.")
        else:
            print(f" -> [Skip] {img_id}: Not found in TSV metadata.")

    print(f"Number of Test Set: {len(target_image_ids)} Valid base records retained: {len(base_records)}")

    # ---------------------------------------------------------
    # STEP 2: Pre-load GM Data for Left Join
    # ---------------------------------------------------------
    if FeatureToggle.INCLUDE_GM_PREDICTION and not Paths.GM_ARC_OUTPUT_DIR.exists():
        FeatureToggle.INCLUDE_GM_PREDICTION = False
        
    gm_data_map = {}
    if FeatureToggle.INCLUDE_GM_PREDICTION:
        for json_path in Paths.GM_ARC_OUTPUT_DIR.glob("*.json"):
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            clean_id = str(data.get("case_id", json_path.stem)).replace("_aligned", "").strip()
            gm_data_map[clean_id] = data.get("suggested_syndromes_list", [])

    # ---------------------------------------------------------
    # STEP 3: Left Join & Write to Output
    # ---------------------------------------------------------
    out_file = Paths.READY_FOR_LLM_JSONL
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, 'w', encoding='utf-8') as f_out:
        for img_id, tsv_data in base_records.items():
            record = {"image_id": img_id}
            record.update(tsv_data)
            
            if FeatureToggle.INCLUDE_GM_PREDICTION and img_id in gm_data_map:
                raw_syndromes = gm_data_map[img_id]
                record["predicted_syndromes"] = [
                    {
                        "rank": idx,
                        "syndrome_name": synd.get("syndrome_name", ""),
                        "omim_id": synd.get("omim_id", "")
                    } for idx, synd in enumerate(raw_syndromes[:30], start=1)
                ]
            
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
            
    print(f"Records saved to {out_file.name}")