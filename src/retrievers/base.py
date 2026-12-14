import json
from pathlib import Path
import numpy as np

class BaseRetriever:
    """ Retrieval interface for all baseline, unimodal, multimodal, and neural-network retrievers"""

    def __init__(self, name, track_ids):
        self.name = name
        self.track_ids = list(track_ids)
        self.id_to_idx = {tid: idx for idx, tid in enumerate(self.track_ids)}

    def _score_query(self, query_id):
        """Return a 1D float array of shape (len(track_ids),) 
        containing similarity/relevance scores between query_id and every catalog track."""
        raise NotImplementedError

    def retrieve(self, query_id, k = 10):
        """
        Actual retrieval function, top-k most similar tracks as (target_id, score) pairs
        sorted descending, excluding query_id
        """
        if query_id not in self.id_to_idx:
            raise KeyError(f"Unknown query_id: '{query_id}'")
        if k <= 0:
            return []

        max_k = min(k, len(self.track_ids) - 1)
        scores = np.array(self._score_query(query_id), dtype=np.float64, copy=True)

        query_idx = self.id_to_idx[query_id]
        scores[query_idx] = -np.inf
        #two stage top-k selection for for better time complexity
        top_indices = np.argpartition(scores, -max_k)[-max_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [
            (self.track_ids[idx], float(scores[idx]))
            for idx in top_indices
        ]

    def retrieve_all(self, k = 200):
        return {tid: self.retrieve(tid, k=k) for tid in self.track_ids}

    def save_cache(
        self,
        filepath,
        k = 200,
    ):
        """Saves results to a JSON file"""
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        results = self.retrieve_all(k=k)
        payload = {
            "retriever": self.name,
            "k": k,
            "results": {
                qid: [[tid, score] for tid, score in recs]
                for qid, recs in results.items()
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        print(f"[{self.name}] Cached top-{k} results for {len(results)} queries -> {out_path}")
        return results

    
def load_cache(filepath):
    """To load cached top-k results"""
    with open(filepath, "r", encoding="utf-8") as f:
        payload = json.load(f)

    return {
        qid: [(item[0], float(item[1])) for item in recs]
        for qid, recs in payload["results"].items()
        }