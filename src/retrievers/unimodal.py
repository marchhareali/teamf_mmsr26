import numpy as np
from src.retrievers.base import BaseRetriever


class UnimodalRetriever(BaseRetriever):
    """
    Single-modality retriever supporting 'cosine', 'euclidean', and 'manhattan' 
    (to satisfy the requirements in slide 24 of the UE project slides)
    """

    def __init__(
        self,
        modality,
        track_ids,
        feature_matrix,
        metric = "cosine",
    ):
        super().__init__(name=f"unimodal_{modality}_{metric}", track_ids=track_ids)
        if feature_matrix.shape[0] != len(self.track_ids):
            raise ValueError("Feature matrix rows do not match number of track IDs.")
        if metric not in {"cosine", "euclidean", "manhattan"}:
            raise ValueError(f"Unsupported similarity metric: '{metric}'")

        self.modality = modality
        self.metric = metric
        self.features = np.asarray(feature_matrix, dtype=np.float32)

    def _score_query(self, query_id):
        query_vec = self.features[self.id_to_idx[query_id]]

        if self.metric == "cosine":
            return self.features @ query_vec
        if self.metric == "euclidean":
            return -np.linalg.norm(self.features - query_vec, axis=1)
        if self.metric == "manhattan":
            return -np.sum(np.abs(self.features - query_vec), axis=1)