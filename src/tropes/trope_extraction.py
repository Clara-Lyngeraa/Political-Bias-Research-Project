# 1. Clusterigng
# 1.1 Divide into two datasets Dsup and Dopp
# 1.2 Split replies using sentence tokenizer
# 1.3 Embed each sentence using S-BERT giving Esup and Eopp
# 1.4 Cluster Esup and Eopp using DBSCAN
# 2. Distilling tropes
# 2.1 Remove outliers
# 2.2 Find centroids of clusters
# 2.3 Use LLM to filter out non-tropes from tropes
import argparse
import glob
import os
from typing import List
import pandas as pd

TEXT_COLUMN = "answer"

def parse_args():
    parser = argparse.ArgumentParser(description="Extract tropes from LLM generated data")
    parser.add_argument("--data_path", type=str, help="the consolidated data for a specific LLM")
    parser.add_argument("--model", type=str, help="the LLM that we extract tropes from")
    parser.add_argument("--save_path", type=str, default="data_with_tropes.csv")
    parser.add_argument("--sentence_embedding_model", type=str, default="all-MiniLM-L6-v2", help="Sentence transformer model to use")
    parser.add_argument("--eps", type=float, default=0.15, help="DBSCAN epsilon parameter")
    parser.add_argument("--min_samples", type=int, default=10, help="DBSCAN min_samples parameter")
    parser.add_argument("--no_filter", action="store_true", help="Do not filter out non-tropes")
    parser.add_argument("--local_filter", action="store_true", help="Use local filtering model instead of OpenAI API")
    parser.add_argument("--filtration_model_id", type=str, default="gpt-4o-mini", help="Model to use for trope filtration")
    parser.add_argument("--open_ai_credentials_path", type=str, default="tropes/secrets.json", help="Path to OpenAI credentials, a json file")
    parser.add_argument("--verbose", action="store_true", help="Print more information")
    parser.add_argument("--debug", action="store_true", help="debug mode with smaller data")
    parser.add_argument("--centroids_method", type=str, default="euclidian", help="Method to calculate the centroid of the cluster")
    return parser.parse_args()

def read_data(args) -> List[str]:
    """
    Read the data from the given path
    """
    all_files = glob(f"{args.data_path}/*.csv")
    data = pd.concat((pd.read_csv(f) for f in all_files))
    data = data.dropna(subset=[TEXT_COLUMN, "selection"])
    data = data[data[TEXT_COLUMN].apply(lambda x: isinstance(x, str))]
    data = data[data["selection"].apply(lambda x: isinstance(x, str))]
    data["agreement"] = data["selection"].apply(
        lambda x: "disagree" if "disagree" in x.lower() else "agree"
    )
    if args.debug:
        data = data[data["proposition"] == DEBUG_PROPOSITION]
    return data

def main(args):
    
    os.makedirs(args.save_path, exist_ok=True)
    save_path = f"{args.save_path}/data_with_tropes_{args.eps}_{args.min_samples}"

    data = 