import json
from pathlib import Path
import numpy as np

class BaseRetriever:
    """General retrieval interface for the baseline, unimodal, multimodal, and neural-network retrievers"""

    def __init__(self, name, track_ids):
        self.name = name
        self.track_ids = list(track_ids)
        self.id_to_idx = {tid: idx for idx, tid in enumerate(self.track_ids)}

    def _score_query(self, query_id):
        """Returns a 1D float array of shape (len(track_ids),) with similarity/relevance scores
        between query_id and every catalog track, you'll need to implement this for each retriever."""

        raise NotImplementedError

    def retrieve(self, query_id, k = 10):
        """Actual retrieval function, top-k most similar tracks as (target_id, score) pairs
        sorted descending, excluding query_id. This is for testing and the UI
        where we pick one song and get 10 recommendations, it's single query."""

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
        '''This functions reuses the retrieve functions but goes through all ~5,000 tracks, 
        I chose the max k=200 since it can always be sliced for smaller ks 
        (also useful if we maybe do the bonus task "In-depth analysis of cutoffs for metrics").'''
        return {tid: self.retrieve(tid, k=k) for tid in self.track_ids}

    def save_cache(self, filepath, k = 200,):
        #Saves the retrieved top-k most similar tracks to a JSON file
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        results = self.retrieve_all(k=k)
        cache_data = {
            "retriever": self.name,
            "k": k,
            "results": {
                qid: [[tid, score] for tid, score in recs]
                for qid, recs in results.items()
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f)

        print(f"[{self.name}] Cached top-{k} results for {len(results)} queries -> {out_path}")
        return results

    
def load_cache(filepath):
    #To load cached top-k results
    with open(filepath, "r", encoding="utf-8") as f:
        cache_data = json.load(f)

    return {
        qid: [(item[0], float(item[1])) for item in recs]
        for qid, recs in cache_data["results"].items()
        }