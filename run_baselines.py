from pathlib import Path
from src.data_loader import load_processed_data
from src.retrievers import RandomRetriever, UnimodalRetriever


def main():
    track_ids, _, features = load_processed_data("data/processed")
    cache_dir = Path("data/processed/cache")

    retrievers = [
        RandomRetriever(track_ids=track_ids, seed=42),
        UnimodalRetriever("lyrics", track_ids=track_ids, feature_matrix=features["lyrics"]),
        UnimodalRetriever("audio", track_ids=track_ids, feature_matrix=features["audio"]),
        UnimodalRetriever("video", track_ids=track_ids, feature_matrix=features["video"]),
    ]

    for retriever in retrievers:
        retriever.save_cache(cache_dir / f"{retriever.name}_top200.json", k=200)

    print("Baseline and unimodal caches generated successfully.")


if __name__ == "__main__":
    main()