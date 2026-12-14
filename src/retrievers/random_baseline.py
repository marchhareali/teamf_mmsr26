import numpy as np
from src.retrievers.base import BaseRetriever


class RandomRetriever(BaseRetriever):
    def __init__(self, track_ids, seed=42):
        super().__init__(name="random", track_ids=track_ids)
        self.seed = seed

    def _score_query(self, query_id):
        #each query track gets its own reproducible random seed
        query_idx = self.id_to_idx[query_id]
        rng = np.random.default_rng(self.seed + query_idx)
        return rng.random(len(self.track_ids))