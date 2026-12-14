teamF/
-├── data/              # This folder is not shown on git due to size (git-ignored), but this was the structure in my local folder in VS Code
-│   ├── raw/           # You have to move the 6 raw Music4All-Onion .tsv files here
-│   └── processed/     # After running processing code, we get aligned matrices, metadata
-│       └── cache/            # Saved JSON file of pre-computed top-200 tracks
-├── src/.....

You'll need to create a virtual environment with pandas, numpy and scikit learn.

There are two scripts to run - data_loader.py and run_baselines.py. You'll populate the data/processed folder and the results of the unimodal system. You should run these scripts locally and get the results for my part in seconds (teamF/data/cache), I figured it's better than uploading it here.

For the next retrievers (Multimodal, NN...), take a look at base.py for the geenral class methods  and retriever interface, you'll also see the `_score_query(self, query_id)` function that you'll need to re-use and implement for each of your retrievers. 
