"""Score saved AbstRCT predictions.

Reads the predictions written by abstRCT_finetune.py
(<run-dir>/abstRCT_<task>_<model>/abstRCT_<task>_results_<epochs>_<test_set>.pickle),
prints a classification report for each test set and saves it next to the predictions:

  acc, aric  classification_report_<test_set>.pickle
  joint      classification_report_{acc,ari,arc}_<test_set>.pickle

Usage:
    python scripts/evaluate.py --task aric --model unsloth/llama-3-8b-Instruct-bnb-4bit
"""

import os
import sys
import json
import pickle
import argparse
import pandas as pd

from pathlib import Path
from sklearn.metrics import classification_report

ABSTRCT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ABSTRCT_DIR))

from utils.post_processing import post_process_acc, post_process_aric, compute_acs_nr


# ********** Joint task (ACC + ARI + ARC from a single prediction) **********

def opposite_component(component_type):

    if component_type == "Premise":
        return "Claim"
    elif component_type == "Claim":
        return "Premise"


def opposite_relation(relation_type):

    if relation_type == "support":
        return "attack"
    else:
        return "support"


def harmonize_preds(grounds, preds, opposite):

    l1, l2 = len(preds), len(grounds)
    if l1 < l2:
        preds = preds + [opposite(x) for x in grounds[l1:]]
    else:
        preds = preds[:l2]

    return preds


def harmonize_all(grounds, preds, opposite):

    for i, (x, y) in enumerate(zip(grounds, preds)):
        if len(x) != len(y):
            preds[i] = harmonize_preds(x, y, opposite)

    task_preds = [item for row in preds for item in row]
    task_grounds = [item for row in grounds for item in row]

    return task_grounds, task_preds


def process_pairs_ari(pairs_l_arg, nr_acs_l):

    pairs_l = []

    for idx, ac_count in enumerate(nr_acs_l):
        for i in range(ac_count):
            for j in range(ac_count):

                if i != j:
                    pair = [i, j]
                    if pair in pairs_l_arg[idx]:
                        pairs_l.append([i, j, "Rel"])
                    else:
                        pairs_l.append([i, j, "N-Rel"])

    return pairs_l


def get_ar_pairs(relations):

    return [[l[0:2] for l in sublist] for sublist in relations]


def get_ar_types(relations):

    types_l = []

    for sublist in relations:
        l_tmp = []
        for l in sublist:
            try:
                l_tmp.append(l[2])
            except:
                l_tmp.append("Support")
        types_l.append(l_tmp)

    return types_l


def post_process_joint(results, nr_acs_l):
    """Return {"acc": (grounds, preds), "ari": (...), "arc": (...)}."""

    grounds_global = [json.loads(x) for x in results["ground_truths"]]
    preds_global = [json.loads(x["content"]) for x in results["predictions"]]

    # ACC
    grounds = [x["component_types"] for x in grounds_global]
    preds = [x["component_types"] for x in preds_global]
    acc = harmonize_all(grounds, preds, opposite_component)

    # ARI
    grounds = get_ar_pairs([x["argument_relations_and_types"] for x in grounds_global])
    preds = get_ar_pairs([x["argument_relations_and_types"] for x in preds_global])
    ari = ([x[2] for x in process_pairs_ari(grounds, nr_acs_l)],
           [x[2] for x in process_pairs_ari(preds, nr_acs_l)])

    # ARC
    grounds = get_ar_types([x["argument_relations_and_types"] for x in grounds_global])
    preds = get_ar_types([x["argument_relations_and_types"] for x in preds_global])
    arc = harmonize_all(grounds, preds, opposite_relation)

    return {"acc": acc, "ari": ari, "arc": arc}


# ********** Main **********

def save_report(grounds, preds, path):

    print(classification_report(grounds, preds, digits=3))

    with open(path, 'wb') as fh:
        pickle.dump(classification_report(grounds, preds, output_dict=True), fh)


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=["acc", "aric", "joint"])
    parser.add_argument("--model", required=True, help="Base model used for fine-tuning, e.g. unsloth/llama-3-8b-Instruct-bnb-4bit.")
    parser.add_argument("--test-sets", nargs="+", default=["neo", "gla", "mix"], choices=["neo", "gla", "mix"])
    parser.add_argument("--epochs", default="5", help="Epoch count in the results file name (default: 5).")
    parser.add_argument("--run-dir", default="finetuned_models_run3", help="Folder holding the fine-tuned models (default: finetuned_models_run3).")
    args = parser.parse_args()

    dataset_dir = os.path.join(ABSTRCT_DIR, "datasets")
    output_dir = os.path.join(ABSTRCT_DIR, args.run_dir, f"""abstRCT_{args.task}_{args.model.split("/")[-1]}""")

    for test_set in args.test_sets:

        print(f"\n********** {args.task} | {test_set} **********\n")

        with open(os.path.join(output_dir, f"""abstRCT_{args.task}_results_{args.epochs}_{test_set}.pickle"""), "rb") as fh:
            results = pickle.load(fh)

        if args.task == "acc":
            task_grounds, task_preds = post_process_acc(results)
            save_report(task_grounds, task_preds, os.path.join(output_dir, f"classification_report_{test_set}.pickle"))

        elif args.task == "aric":
            nr_acs_l = compute_acs_nr(test_set, dataset_dir)
            task_grounds, task_preds = post_process_aric(results, nr_acs_l)
            save_report(task_grounds, task_preds, os.path.join(output_dir, f"classification_report_{test_set}.pickle"))

        else:
            nr_acs_l = compute_acs_nr(test_set, dataset_dir)
            for subtask, (task_grounds, task_preds) in post_process_joint(results, nr_acs_l).items():
                print(f"--- {subtask}")
                save_report(task_grounds, task_preds, os.path.join(output_dir, f"classification_report_{subtask}_{test_set}.pickle"))


if __name__ == "__main__":
    main()
