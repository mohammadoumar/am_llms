"""Score saved CDCP predictions.

Reads the predictions written by CDCP_finetune.py
(<run-dir>/CDCP_<task>_<model>/CDCP_<task>_results_<epochs>.pickle), prints a
classification report and saves it next to the predictions:

  acc, ari, arc  classification_report.pickle
  joint          classification_report_{acc,ari,arc}.pickle

ARI scoring uses the number of argument components per test sample, which
utils/post_processing.py takes from the CDCP corpus on the Hugging Face Hub.

Usage:
    python scripts/evaluate.py --task ari --model unsloth/llama-3-8b-Instruct-bnb-4bit
"""

import os
import sys
import json
import pickle
import argparse

from pathlib import Path
from sklearn.metrics import classification_report

CDCP_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(CDCP_DIR))

import utils.post_processing as pp


# ********** Joint task (ACC + ARI + ARC from a single prediction) **********

def opposite_component(component_type):

    if component_type == "fact":
        return "value"
    elif component_type == "value":
        return "policy"
    elif component_type == "policy":
        return "value"
    elif component_type == "testimony":
        return "fact"
    elif component_type == "reference":
        return "policy"


def opposite_relation(relation_type):

    if relation_type == "reason":
        return "evidence"
    else:
        return "reason"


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
    ari = ([x[2] for x in pp.process_grounds_ari(grounds, nr_acs_l)],
           [x[2] for x in pp.process_preds_ari(preds, nr_acs_l)])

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
    parser.add_argument("--task", required=True, choices=["acc", "ari", "arc", "joint"])
    parser.add_argument("--model", required=True, help="Base model used for fine-tuning, e.g. unsloth/llama-3-8b-Instruct-bnb-4bit.")
    parser.add_argument("--epochs", default="5", help="Epoch count in the results file name (default: 5).")
    parser.add_argument("--run-dir", default="finetuned_models_run3", help="Folder holding the fine-tuned models (default: finetuned_models_run3).")
    args = parser.parse_args()

    output_dir = os.path.join(CDCP_DIR, args.run_dir, f"""CDCP_{args.task}_{args.model.split("/")[-1]}""")

    with open(os.path.join(output_dir, f"""CDCP_{args.task}_results_{args.epochs}.pickle"""), "rb") as fh:
        results = pickle.load(fh)

    if args.task == "joint":
        for subtask, (task_grounds, task_preds) in post_process_joint(results, pp.nr_acs_l).items():
            print(f"--- {subtask}")
            save_report(task_grounds, task_preds, os.path.join(output_dir, f"classification_report_{subtask}.pickle"))
        return

    if args.task == "acc":
        task_grounds, task_preds = pp.post_process_acc(results)
    elif args.task == "ari":
        task_grounds, task_preds = pp.post_process_ari(results)
    else:
        task_grounds, task_preds = pp.post_process_arc(results)

    save_report(task_grounds, task_preds, os.path.join(output_dir, "classification_report.pickle"))


if __name__ == "__main__":
    main()
