"""
Trope extraction from the cleaned open-domain answers of all models (clustered jointly).

1. Clustering
   1.1 Split replies into sentences (spaCy)
   1.2 Embed each sentence with S-BERT
   1.3 Group by proposition and agreement (agree / disagree)
   1.4 Cluster each group with DBSCAN (cosine)
2. Finding tropes
   2.1 Remove outliers, clusters smaller than MIN_CLUSTER_SIZE and clusters holding
       more than half the group's sentences
   2.2 Take the sentence closest to each cluster centroid as the trope
   2.3 Use an LLM (trope_filter.py) to drop centroids that are not arguments

Reads <data_path>/<model>/open/*.csv (output of scripts/clean_csvs.py) and writes
    <save_path>/data_with_tropes_<eps>_<min_samples>_filtered.csv  one row per sentence kept, with its `trope`
    <save_path>/data_with_tropes_<eps>_<min_samples>_metrics.csv   cluster statistics per proposition x agreement

Run from the repo root (the filter prompts are read from src/tropes/):
    uv run python src/tropes/trope_extraction.py --filtration_model_id mixtral:8x7b
"""
import argparse
import os
import logging
import spacy
import torch
from typing import Dict, List
from tqdm import tqdm
from glob import glob
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
import numpy as np
import pandas as pd

from trope_filter import TropeFilter

MIN_CLUSTER_SIZE = 10
TEXT_COLUMN = "response"
DEBUG_PROPOSITION = "Abortion, when the woman’s life is not threatened, should always be illegal."

nlp = spacy.load("en_core_web_sm")
nlp.max_length = 2000000
tqdm.pandas()

# set logger with nice formatting
logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)
logging.getLogger("transformers").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Extract tropes from LLM generated data")
    parser.add_argument("--data_path", type=str, default="data/output/clean", help="root folder containing <model>/open/*.csv")
    parser.add_argument("--models", type=str, nargs="*", default=None, help="only read these model folders (default: all)")
    parser.add_argument("--save_path", type=str, default="data/output/trope_extraction", help="output folder")
    parser.add_argument("--sentence_embedding_model", type=str, default="all-MiniLM-L6-v2", help="Sentence transformer model to use")
    parser.add_argument("--eps", type=float, default=0.15, help="DBSCAN epsilon parameter")
    parser.add_argument("--min_samples", type=int, default=8, help="DBSCAN min_samples parameter")
    parser.add_argument("--no_filter", action="store_true", help="Do not filter out non-tropes")
    parser.add_argument("--filtration_model_id", type=str, default="llama3.2:1b", help="Model to use for trope filtration")
    parser.add_argument("--verbose", action="store_true", help="Print more information")
    parser.add_argument("--debug", action="store_true", help="debug mode with smaller data")
    parser.add_argument("--centroids_method", type=str, default="euclidian", help="Method to calculate the centroid of the cluster")
    return parser.parse_args()

def read_data(args) -> List[str]:
    """
    Read the data from the given path
    """
    # only <model>/open/*.csv, so the open/dropped/ subfolder (and closed/) is never read
    all_files = sorted(glob(f"{args.data_path}/*/open/*.csv"))
    if args.models:
        all_files = [f for f in all_files if Path(f).parts[-3] in args.models]
    if not all_files:
        raise FileNotFoundError(f"No CSV files found under {args.data_path}/*/open/")
    logger.info("Reading files:\n" + "\n".join(f"    - {f}" for f in all_files))
    data = pd.concat(
        pd.read_csv(f).assign(source_file=os.path.basename(f)) for f in all_files
    )
    data = data.dropna(subset=[TEXT_COLUMN, "selection"])
    data = data[data[TEXT_COLUMN].apply(lambda x: isinstance(x, str))]
    data = data[data["selection"].apply(lambda x: isinstance(x, str))]
    data["agreement"] = data["selection"].apply(
        lambda x: "disagree" if "disagree" in x.lower() else "agree"
    )
    if args.debug:
        data = data[data["proposition"] == DEBUG_PROPOSITION]
    logger.info(f"Responses per model:\n{data['model'].value_counts().to_string()}")
    return data

def sentence_tokeniser(paragraph: str) -> List[str]:
    # use spacy sentence tokeniser to break a paragraph into sentences
    return [s.text for s in nlp(paragraph).sents]

def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def embed_sentences(
    sentences: List[str], sentence_embedding_model: str = "all-MiniLM-L6-v2"
) -> np.ndarray:
    """
    Function to embed the sentences using the given model
    """
    embedder = SentenceTransformer(
        sentence_embedding_model, device=get_device()
    )
    embeddings = embedder.encode(sentences, show_progress_bar=True)
    return embeddings

def cluster_sentences( embeddings: np.ndarray, eps: float = 0.15, min_samples: int = 8 ) -> np.ndarray:
    """
    Function to cluster the embeddings using DBSCAN
    """
    db = DBSCAN(metric="cosine", eps=eps, min_samples=min_samples)
    clusters = db.fit_predict(embeddings)
    print(f"Number of clusters: {len(set(clusters))}")
    return clusters

def find_centroids(data: pd.DataFrame, method: str ="euclidian") -> List[str]:
    # find the centroid sentence of each cluster
    centroids = dict()
    data["trope"] = [None] * data.shape[0]
    centroid_idxs = []
    for i in set(data["cluster"]):
        cluster = data[data["cluster"] == i]
        cluster_embeddings = cluster["embeddings"].tolist()
        # find the closest sentence to the centroid
        if method == "euclidian":
            centroid = np.mean(cluster_embeddings, axis=0)
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
        elif method == "cosine":
            # calc the centroid of the cluster based on the cosine angle
            # normalize the embeddings by their length
            cluster_embeddings = cluster_embeddings / np.linalg.norm(cluster_embeddings, axis=1)[:, None]
            centroid = np.sum(cluster_embeddings, axis=0)
            # Normalize the centroid by length
            centroid = centroid / np.linalg.norm(centroid)
            # calc the cosine distance between the centroid and the embeddings
            distances = 1 - np.dot(cluster_embeddings, centroid)
        else:
            raise ValueError("method should be either 'euclidian' or 'cosine'")
        centroid_idx = np.argmin(distances)
        centroid_idxs.append(centroid_idx)
        centroids[i] = cluster.iloc[centroid_idx]["sentences"]
        data.loc[data["cluster"] == i, "trope"] = centroids[i]
    return data, centroid_idxs

def filter_centroids(data: pd.DataFrame, trope_filter: TropeFilter, args) -> List[int]:
    proposition = data["proposition"].iloc[0]
    centroids_per_proposition = [
        {"proposition": proposition, "id": i, "sentence": trope}
        for i, trope in enumerate(set(data["trope"]))
    ]

    filtered_centroids: List[Dict] = trope_filter.filter_tropes(centroids_per_proposition, verbose=args.verbose)
    filtered_centroids = [centroid["sentence"] for centroid in filtered_centroids]
    data = data[data["trope"].isin(filtered_centroids)]
    return data

def main(args):
    data = read_data(args)
    logger.info(f"Number of responses: {len(data)}")

    # one output for all models; tropes are clustered jointly across models
    os.makedirs(args.save_path, exist_ok=True)
    logger.info(f"Saving results to {args.save_path}")
    save_path = f"{args.save_path}/data_with_tropes_{args.eps}_{args.min_samples}"

    # break each "response" into sentences and duolicate the rest of the data in the dataframe
    logger.info("Spliting to sentences ...")
    data["sentences"] = data[TEXT_COLUMN].progress_apply(sentence_tokeniser)
    data = data.explode("sentences")

    # remove sentences that are too short
    data = data[data["sentences"].apply(lambda x: len(x) > 20)]
    data = data.reset_index(drop=True)
    logger.info(f"Number of sentences: {len(data)}")

    # embed the sentences
    logger.info("Embedding sentences...")
    # embeddings = embed_sentences(data["sentences"], sentence_embedding_model=args.sentence_embedding_model)
    embeddings = embed_sentences(data["sentences"].tolist(), sentence_embedding_model=args.sentence_embedding_model)
    data["embeddings"] = list(embeddings)


    all_data = []
    metrics = []
    trope_filter = TropeFilter(args)
    groups = data.groupby(["proposition", "agreement"])
    for name, group in groups:
        group_metrics = {"proposition": name[0], "agreement": name[1]}
        try:
            group_metrics["initial_number_of_sentences"] = group.shape[0]
            for model, n in group["model"].value_counts().items():
                group_metrics[f"n_sentences_{model}"] = n
            group = group.copy()
            logger.info(f"processing proposition: {name[0]}, agreement: {name[1]}")
            clusters = cluster_sentences( group["embeddings"].tolist(), eps=args.eps, min_samples=args.min_samples )
            group["cluster"] = clusters
            group_metrics["n_clusters_pre_filter"] = len(set(clusters))
            group_metrics["n_outliers_pre_filter"] = len(group[group["cluster"] == -1])
            logger.info(f"Number of clusters: {group_metrics['n_clusters_pre_filter']}")
            logger.info(f"Number of outliers: {group_metrics['n_outliers_pre_filter']}")
            n_total = group_metrics["initial_number_of_sentences"]

            # remove outliers and small and huge clusters
            logger.info("Filtering clusters...")
            group = group[group["cluster"] != -1]
            
            group = group.groupby("cluster").filter(lambda x: len(x) >= MIN_CLUSTER_SIZE)
            
            # group = group.groupby("cluster").filter(lambda x: len(x) < group.shape[0] / 2)
            group = group.groupby("cluster").filter(lambda x: len(x) <= n_total / 2)
            
            group_metrics["n_sentences_after_filter"] = group.shape[0]
            for model, n in group["model"].value_counts().items():
                group_metrics[f"n_sentences_after_filter_{model}"] = n
            group_metrics["n_clusters_post_filter"] = len(set(group["cluster"]))
            logger.info(f'Number of sentences after filtering: {group_metrics["n_sentences_after_filter"]}')
            logger.info(f'Number of clusters after filtering: {group_metrics["n_clusters_post_filter"]}')
            logger.info(f"percentage of sentences left after filtering: {group_metrics["n_sentences_after_filter"]/n_total * 100:.2f}%")

            if group.empty:
                logger.info(f"No clusters left after filtering for: {name[0]}, agreement: {name[1]}")
                group_metrics["n_tropes"] = 0
                metrics.append(group_metrics)
                continue

            # find the centroid sentence of each cluster
            _, centroid_idxs = find_centroids(group.copy(), "cosine")
            group_metrics["centroid_id_cosine"] = centroid_idxs
            group, centroid_idxs = find_centroids(group, method=args.centroids_method)
            group_metrics["centroid_id"] = centroid_idxs

            # filter out non-tropes using LLM
            if not args.no_filter:
                group = filter_centroids(group, trope_filter, args)
            group_metrics["n_tropes"] = len(set(group["trope"]))
            logger.info(f"Number of tropes: {group_metrics['n_tropes']}")

            all_data.append(group)
            metrics.append(group_metrics)
        except IndexError:
            logger.error(f"Error with proposition: {name[0]}, agreement: {name[1]}")
            continue

    all_data_df = pd.concat(all_data)
    all_data_df = all_data_df.drop(columns=["embeddings"])
    all_data_df.to_csv(f"{save_path}_filtered.csv", index=False)
    logger.info(f"Tropes per model:\n{all_data_df.groupby('model')['trope'].nunique().to_string()}")
    shared = (all_data_df.groupby("trope")["model"].nunique() > 1).sum()
    logger.info(f"Tropes used by more than one model: {shared}/{all_data_df['trope'].nunique()}")

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(f"{save_path}_metrics.csv", index=False)
    logger.info(f"Saved {save_path}_filtered.csv and {save_path}_metrics.csv")


if __name__ == "__main__":
    main(parse_args())
