import argparse

from eval.eval_gold_v2 import run_evaluation as run_evaluation_gold
from eval.eval_rag_v2 import run_evaluation as run_evaluation_synthetic
from eval.generate_eval_dataset import generate_dataset

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Evaluate the vector database")
parser.add_argument("--gen-dataset", action="store_true", help="Generate evaluation dataset")
parser.add_argument("-ma", "--max-articles", type=int, default=10, help="Maximum number of articles to generate")
parser.add_argument("-qpa", "--questions-per-article", type=int, default=2, help="Number of questions to generate per article")
parser.add_argument("-se", "--seed", type=int, default=42, help="Random seed for reproducibility")
parser.add_argument("-es", "--eval-synthetic", action="store_true", help="Evaluate the synthetic dataset")
parser.add_argument("-eg", "--eval-gold", action="store_true", help="Evaluate the gold dataset")
args = parser.parse_args()
gen_dataset = args.gen_dataset
ma = args.max_articles
qpa = args.questions_per_article
se = args.seed
eval_synthetic = args.eval_synthetic
eval_gold = args.eval_gold


def eval_vdb():
    
    print("Starting evaluation process...---------------------------")
    
    if gen_dataset:
        print("Generating synthetic evaluation dataset...---------------------------")
        generate_dataset(max_articles=ma, questions_per_article=qpa, seed=se)
        print("Synthetic evaluation dataset generated. ---------------------------")

    if eval_synthetic:
        print("Running evaluation of synthetic dataset...---------------------------")
        run_evaluation_synthetic()
        print("Evaluation of synthetic dataset completed. ---------------------------")
  
    if eval_gold:
        print("Running evaluation of gold dataset...---------------------------")
        run_evaluation_gold()
        print("Evaluation of gold dataset completed. ---------------------------")
    
    
    
    print("Evaluation completed. ---------------------------")
    
    
if __name__ == "__main__":
    eval_vdb()
