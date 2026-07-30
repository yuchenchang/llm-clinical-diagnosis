import pandas as pd
from pathlib import Path
import ast
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import Paths, Models

def generate_wide_rank_details(openai_csv: Path, gemini_csv: Path, gestalt_csv: Path, gt_tsv: Path, output_csv: Path):

    df_list = []
    
    # Load openai file
    if openai_csv.exists():
        df_o = pd.read_csv(openai_csv)
        df_o['model'] = 'OpenAI'
        df_list.append(df_o)
    else:
        print(f"⚠️ Cannot find {openai_csv}")

    # Load gemini file
    if gemini_csv.exists():
        df_g = pd.read_csv(gemini_csv)
        df_g['model'] = 'Gemini'
        df_list.append(df_g)
    else:
        print(f"⚠️ Cannot find {gemini_csv}")

    if gestalt_csv.exists():
        df_ges = pd.read_csv(gestalt_csv)
        df_ges['model'] = 'Gestalt'
        df_list.append(df_ges)
    else:
            print(f"⚠️ Cannot find {gestalt_csv}")

    if not df_list:
        print("❌ Cannot file any files")
        return

    long_df = pd.concat(df_list, ignore_index=True)

    long_df['image_id'] = long_df['image_id'].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    long_df['syndrome_id'] = long_df['syndrome_id'].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()

    long_df = long_df.drop_duplicates(subset=['image_id', 'model', 'rank'])
    wide_df = long_df.pivot(index=['image_id', 'model'], columns='rank', values='syndrome_id').reset_index()
    rank_cols = [col for col in wide_df.columns if isinstance(col, (int, float))]
    rename_dict = {i: f'top_{int(i)}' for i in rank_cols}
    wide_df = wide_df.rename(columns=rename_dict)

    gt_df = pd.read_csv(gt_tsv, sep='\t')
    gt_df['image_ids'] = gt_df['image_ids'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    gt_exploded = gt_df.explode('image_ids')
    
    gt_exploded = gt_exploded.rename(columns={'image_ids': 'image_id', 'OMIM': 'syndrome_id_gt'})
    gt_exploded['image_id'] = gt_exploded['image_id'].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    gt_exploded['syndrome_id_gt'] = gt_exploded['syndrome_id_gt'].astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
    
    base_df = gt_exploded[['image_id', 'syndrome_id_gt']].drop_duplicates()

    final_df = wide_df.merge(base_df, on='image_id', how='left')

    def get_correct_rank(row):
        gt = str(row['syndrome_id_gt']).strip()
        for i in range(1, 31):
            col_name = f'top_{i}'
            if col_name in row and str(row[col_name]).strip() == gt:
                return i
        return None

    final_df['correct_rank'] = final_df.apply(get_correct_rank, axis=1)

    for i in range(1, 31):
        col = f'top_{i}'
        if col not in final_df.columns:
            final_df[col] = None

    final_cols = ['image_id', 'model', 'syndrome_id_gt', 'correct_rank'] + [f'top_{i}' for i in range(1, 31)]
    final_df = final_df[final_cols]
    

    final_df = final_df.rename(columns={'image_id': 'Image_ID'})
    final_df = final_df.sort_values(by=['Image_ID', 'model'])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"Save to: {output_csv}")