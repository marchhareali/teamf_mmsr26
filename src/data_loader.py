import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

RAW_FILES = {
    "info": "id_information_mmsr.tsv",
    "metadata": "id_metadata_mmsr.tsv",
    "youtube": "id_url_mmsr.tsv",
    "lyrics": "id_lyrics_bert_mmsr.tsv",
    "audio": "id_mfcc_bow_mmsr.tsv",
    "video": "id_vgg19_mmsr.tsv",
}


def _read_tsv(filepath):
    #Load .tsv file + standardize to 'id'
    if not filepath.exists():
        raise FileNotFoundError(f"Missing expected dataset file: {filepath}")
    df = pd.read_csv(filepath, sep="\t")
    id_col = "id" if "id" in df.columns else df.columns[0]
    df = df.rename(columns={id_col: "id"})
    df["id"] = df["id"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["id"], keep="first")
    return df


def prepare_dataset(
    raw_dir="data/raw",
    processed_dir="data/processed",
):
    '''Loading raw .tsv files, aligning tables with sorted track ID order and 
    L2-normalization (for cosine similarity), then saving outputs.'''
    raw_path = Path(raw_dir)
    out_path = Path(processed_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("Loading raw .tsv files...")
    tables = {name: _read_tsv(raw_path / fname) for name, fname in RAW_FILES.items()}

    #Get sorted intersection of track IDs to only keep tracks present across all 6 files
    id_sets = [set(df["id"]) for df in tables.values()]
    common_ids = sorted(set.intersection(*id_sets))
    if not common_ids:
        raise ValueError("No overlapping track IDs found across the .tsv files.")

    for name, df in tables.items():
        diff = len(df) - len(common_ids)
        if diff > 0:
            print(f"  [Warning] Dropped {diff} unmatched track IDs from '{name}'.")

    print(f"Aligned {len(common_ids)} common tracks across all files.")

    #merge into aligned metadata table
    meta_df = pd.DataFrame({"id": common_ids})
    for name in ("info", "metadata", "youtube"):
        df = tables[name].set_index("id").loc[common_ids].reset_index()
        # to avoid duplicate columns if files overlap on non-id fields
        new_cols = ["id"] + [c for c in df.columns if c not in meta_df.columns]
        meta_df = meta_df.merge(df[new_cols], on="id", how="left")

    meta_df.to_csv(out_path / "metadata.csv", index=False)
    with open(out_path / "track_ids.json", "w", encoding="utf-8") as f:
        json.dump(common_ids, f, indent=2)

    # L2-normalize feature matrices for each modality
    for modality in ("lyrics", "audio", "video"):
        feat_df = tables[modality].set_index("id").loc[common_ids]
        matrix = feat_df.to_numpy(dtype=np.float32)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        matrix_norm = normalize(matrix, norm="l2", axis=1)

        np.save(out_path / f"features_{modality}.npy", matrix_norm)
        print(f"Saved {modality}: shape={matrix_norm.shape}, L2-normalized.")

    print(f"Processed files written to '{out_path.resolve()}'.")


def load_processed_data(processed_dir="data/processed",):
    #Use this to load aligned IDs, metadata, and features
    p = Path(processed_dir)
    with open(p / "track_ids.json", "r", encoding="utf-8") as f:
        track_ids = json.load(f)

    metadata = pd.read_csv(p / "metadata.csv")
    features = {
        modality: np.load(p / f"features_{modality}.npy")
        for modality in ("lyrics", "audio", "video")
    }
    return track_ids, metadata, features


if __name__ == "__main__":
    prepare_dataset()