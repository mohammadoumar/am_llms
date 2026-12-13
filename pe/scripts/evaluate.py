"""Score saved Persuasive Essays (PE) predictions.

Reads the predictions written by PE_finetune.py
(finetuned_models/PE_<task>_<context>_<tags>_<model>/PE_<task>_results_<epochs>.pickle),
prints a classification report and saves it next to the predictions as
classification_report.pickle.

Usage:
    python scripts/evaluate.py --task ari --context paragraph --model unsloth/Qwen2-7B-Instruct-bnb-4bit
    python scripts/evaluate.py --task acc --context essay --tags --model unsloth/Qwen2-7B-Instruct-bnb-4bit
"""

import os
import sys
import pickle
import argparse

from pathlib import Path
from sklearn.metrics import classification_report

PE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PE_DIR))

from utils.post_processing import post_process_acc, post_process_ari, post_process_arc

POST_PROCESS = {"acc": post_process_acc, "ari": post_process_ari, "arc": post_process_arc}


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=list(POST_PROCESS))
    parser.add_argument("--model", required=True, help="Base model used for fine-tuning, e.g. unsloth/Qwen2-7B-Instruct-bnb-4bit.")
    parser.add_argument("--context", required=True, choices=["essay", "paragraph"])
    parser.add_argument("--tags", action="store_true", help="The model was trained with paragraph tags (wtags).")
    parser.add_argument("--epochs", default="5", help="Epoch count in the results file name (default: 5).")
    args = parser.parse_args()

    tags = "wtags" if args.tags else "wotags"
    output_dir = os.path.join(PE_DIR, "finetuned_models", f"""PE_{args.task}_{args.context}_{tags}_{args.model.split("/")[-1]}""")

    with open(os.path.join(output_dir, f"""PE_{args.task}_results_{args.epochs}.pickle"""), "rb") as fh:
        results = pickle.load(fh)

    task_grounds, task_preds = POST_PROCESS[args.task](results)

    print(classification_report(task_grounds, task_preds, digits=3))

    with open(os.path.join(output_dir, "classification_report.pickle"), 'wb') as fh:
        pickle.dump(classification_report(task_grounds, task_preds, output_dict=True), fh)


if __name__ == "__main__":
    main()
