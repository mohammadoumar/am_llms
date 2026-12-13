"""Print argument-relation statistics for an AbstRCT split.

Shows, for the chosen CSV:
  - the distribution of relation types (afu column),
  - how many abstracts contain an argument component typed 'none' after the first one,
  - the number of distinct argument relations per abstract and in total.

Usage:
    python scripts/data_statistics.py --split neo/test.csv
"""

import os
import re
import argparse
import pandas as pd

from pathlib import Path

ABSTRCT_DIR = Path(__file__).resolve().parent.parent


def check_nones(x):

    aty_l = x.aty.split(" ")
    flag = 0

    for idx, content in enumerate(aty_l):
        if content == 'none' and idx != 0:
            flag = 1
    return flag


def get_unique(x):

    input_string = x.rel_pairs

    pairs = re.findall(r'\(.*?\)', input_string)

    # Count distinct relation pairs
    unique_items = sorted(set(pairs))

    return len(unique_items)


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="neo/test.csv", help="CSV under the data folder (default: neo/test.csv).")
    parser.add_argument("--data-dir", default=str(ABSTRCT_DIR / "data"))
    args = parser.parse_args()

    df = pd.read_csv(os.path.join(args.data_dir, args.split))

    print("Relation types (afu):")
    print(df.afu.value_counts(), "\n")

    df_essay = df.fillna('').groupby(["doc_id"]).agg({"text": "".join, "aty": " ".join}).reset_index()
    df_essay['none_check'] = df_essay.apply(lambda x: check_nones(x), axis=1)

    print("Abstracts with a 'none' component after the first one:")
    print(df_essay['none_check'].value_counts(), "\n")

    grouped_df = df.groupby('doc_id').agg(lambda x: ', '.join(map(str, x))).reset_index()
    grouped_df["rel_lengths"] = grouped_df.apply(lambda x: get_unique(x), axis=1)

    print("Distinct argument relations per abstract:")
    print(grouped_df.rel_lengths.describe(), "\n")
    print("Total argument relations:", sum(grouped_df.rel_lengths))


if __name__ == "__main__":
    main()
