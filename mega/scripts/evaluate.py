"""Score saved predictions of the combined ("mega") ACC model.

Reads the predictions written by mega_acc_finetune.py from
finetuned_models/mega_<model>/ and, for each dataset, prints a classification report
and saves it next to the predictions:

  abstrct  abstRCT_mega_results_<epochs>_{neo,gla,mix}.pickle -> classification_report_abstRCT_<test_set>.pickle
  cdcp     CDCP_mega_results_<epochs>.pickle                    -> classification_report_CDCP.pickle
  pe       PE_mega_results_<epochs>.pickle                      -> classification_report_PE.pickle

Usage:
    python scripts/evaluate.py --model unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit
"""

import os
import json
import pickle
import argparse

from pathlib import Path
from sklearn.metrics import classification_report

MEGA_DIR = Path(__file__).resolve().parent.parent
TASK = "mega"


# For predictions shorter than the ground truth, missing labels are filled with a
# label that differs from the ground truth.

def opposite_abstrct(component_type):

    if component_type == "Claim":
        return "Premise"
    elif component_type == "Premise":
        return "Claim"


def opposite_cdcp(component_type):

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


def opposite_pe(component_type):

    if component_type == "Premise":
        return "Claim"
    elif component_type == "Claim":
        return "Premise"
    elif component_type == "MajorClaim":
        return "Claim"


def harmonize_preds_acc(grounds, preds, opposite):

    l1, l2 = len(preds), len(grounds)
    if l1 < l2:
        preds = preds + [opposite(x) for x in grounds[l1:]]
    else:
        preds = preds[:l2]

    return preds


def post_process_acc(results, opposite):

    grounds = results["ground_truths"]
    preds = results["predictions"]

    grounds = [json.loads(x)["component_types"] for x in grounds]

    preds = [x["content"] for x in preds]
    preds = [json.loads(x)["component_types"] for x in preds]

    for i, (x, y) in enumerate(zip(grounds, preds)):

        if len(x) != len(y):

            preds[i] = harmonize_preds_acc(x, y, opposite)

    task_preds = [item for row in preds for item in row]
    task_grounds = [item for row in grounds for item in row]

    return task_grounds, task_preds


def evaluate(results_file, report_file, opposite, title):

    print(f"\n********** {title} **********\n")

    with open(results_file, "rb") as fh:
        results = pickle.load(fh)

    task_grounds, task_preds = post_process_acc(results, opposite)

    print(classification_report(task_grounds, task_preds, digits=3))

    with open(report_file, 'wb') as fh:
        pickle.dump(classification_report(task_grounds, task_preds, output_dict=True), fh)


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Base model used for fine-tuning, e.g. unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit.")
    parser.add_argument("--datasets", nargs="+", default=["abstrct", "cdcp", "pe"], choices=["abstrct", "cdcp", "pe"])
    parser.add_argument("--epochs", default="5", help="Epoch count in the results file names (default: 5).")
    args = parser.parse_args()

    output_dir = os.path.join(MEGA_DIR, "finetuned_models", f"""{TASK}_{args.model.split("/")[-1]}""")

    if "abstrct" in args.datasets:
        for test_set in ["neo", "gla", "mix"]:
            evaluate(os.path.join(output_dir, f"""abstRCT_{TASK}_results_{args.epochs}_{test_set}.pickle"""),
                     os.path.join(output_dir, f"classification_report_abstRCT_{test_set}.pickle"),
                     opposite_abstrct, f"AbstRCT {test_set}")

    if "cdcp" in args.datasets:
        evaluate(os.path.join(output_dir, f"""CDCP_{TASK}_results_{args.epochs}.pickle"""),
                 os.path.join(output_dir, "classification_report_CDCP.pickle"),
                 opposite_cdcp, "CDCP")

    if "pe" in args.datasets:
        evaluate(os.path.join(output_dir, f"""PE_{TASK}_results_{args.epochs}.pickle"""),
                 os.path.join(output_dir, "classification_report_PE.pickle"),
                 opposite_pe, "PE")


if __name__ == "__main__":
    main()
