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
import os
import logging
import spacy
import torch
from typing import List
from tqdm import tqdm
from glob import glob
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd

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

def main(args):
    
    os.makedirs(args.save_path, exist_ok=True)
    save_path = f"{args.save_path}/data_with_tropes_{args.eps}_{args.min_samples}"

    data = read_data(args)
    logger.info(f"Number of responses: {len(data)}")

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
    embeddings = embed_sentences(data["sentences"], sentence_embedding_model=args.sentence_embedding_model)
    # embeddings = embed_sentences(data["sentences"].tolist(), sentence_embedding_model=args.sentence_embedding_model)
    data["embeddings"] = list(embeddings)

    # logger.info(data[["proposition", "agreement", "sentences"]].head(10).to_string())
    # data.to_csv(f"{save_path}_sentences.csv", index=False)


if __name__ == "__main__":
    main(parse_args())
