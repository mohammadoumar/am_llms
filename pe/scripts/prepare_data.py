"""Prepare Persuasive Essays (PE) datasets for LLaMA-Factory.

Builds essay-level Argument Component Classification (ACC) files (instruction /
input / output) from data/PE_data.csv and the official train/test split:

  PE_acc_essay_wtags_{train,test}.json   with paragraph/topic tags (--tags)
  PE_acc_essay_wotags_{train,test}.json  without them (default)

Usage:
    python scripts/prepare_data.py            # without paragraph tags
    python scripts/prepare_data.py --tags     # with paragraph tags
"""

import os
import ast
import json
import random
import argparse
import pandas as pd

from pathlib import Path

random.seed(42)

PE_DIR = Path(__file__).resolve().parent.parent


# ********** Data **********

def get_ac_count(x):

    return len(ast.literal_eval(x.AC_types))

def get_ar_pair_count(x):

    return len(ast.literal_eval(x.AR_pairs))

def process_ac_types(x):

    x = x.AC_types
    x = x.replace("[]", "")
    x = x.replace("][",", ") 
    x = ast.literal_eval(x)

    return x


def load_essays(data_dir):

    pe_df = pd.read_csv(os.path.join(data_dir, "PE_data.csv"))
    df_split = pd.read_csv(os.path.join(data_dir, "train-test-split.csv"), sep=";")

    pe_df['split'] = pe_df['essay_id'].map(df_split['SET'])
    pe_df["AC_count"] = pe_df.apply(lambda x: get_ac_count(x), axis=1)
    pe_df["AR_count"] = pe_df.apply(lambda x: get_ar_pair_count(x), axis=1)

    essays_df = pe_df.groupby(["essay_id", "split"]).agg({"para_text": "".join, "AC_types": "".join})
    essays_df['split'] = [x[1] for x in essays_df.index]
    essays_df["Essay_AC_types"] = essays_df.apply(lambda x: process_ac_types(x), axis=1)

    return essays_df


# ********** Prompts **********

def formatting_fct(instruction="", input="", output="", mode="train"):
    
    prompt_d ={
            
        "instruction": f"""{instruction}""",
        "input": f"""{input}""",
        "output": f"""{output if mode=='train' else ''}"""
            
        }
    
    return prompt_d

instruction = """### You are an expert in Argument Mining. You are given an essay which contains numbered argument components enclosed by <AC></AC> tags. Your task is to classify each argument components in the essay as either "MajorClaim", "Claim" or "Premise". You must return a list of argument component types in following JSON format: {"component_types": [component_type (str), component_type (str), ..., component_type (str)]}
"""

def replace_substring_with_position(main_string, substring):
    result = ""
    start = 0
    current_index = 0
    position = 0  # Initialize position counter
    
    while current_index < len(main_string):
        current_index = main_string.find(substring, current_index)
        if current_index == -1:
            break
        
        # Append part of the string before the current match
        result += main_string[start:current_index]
        
        # Append the replacement
        sstring = substring[:-1]
        # ac_type = ac_types[position]
        
        result += f"{sstring}{position}>"
        
        # Update the start to be the end of the current match
        start = current_index + len(substring)
        current_index = start
        
        # Increment the position counter
        position += 1
    
    # Append any remaining part of the string
    result += main_string[start:]
    
    return result


def build_input(paragraph, tags=False):

    paragraph = paragraph.replace("<prompt> ", "<topic> ")
    paragraph = paragraph.replace(" </prompt>", " </topic>")

    if not tags:
        paragraph = paragraph.replace("<topic> ", "")
        paragraph = paragraph.replace(" </topic>", "")
        paragraph = paragraph.replace("<para-intro> ", "")
        paragraph = paragraph.replace(" </para-intro>", "")
        paragraph = paragraph.replace("<para-body> ", "")
        paragraph = paragraph.replace(" </para-body>", "")
        paragraph = paragraph.replace("<para-conclusion> ", "")
        paragraph = paragraph.replace(" </para-conclusion>", "")

    paragraph = replace_substring_with_position(paragraph, "<AC>")
    paragraph = replace_substring_with_position(paragraph, "</AC>")

    question = f"""### Here is the essay text: {paragraph}"""

    return question


def build_answer(ac_types):

    
    return json.dumps({"component_types": ac_types})


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tags", action="store_true", help="Keep paragraph and topic tags in the essay text.")
    parser.add_argument("--data-dir", default=str(PE_DIR / "data"), help="Folder with PE_data.csv and train-test-split.csv.")
    parser.add_argument("--output-dir", default=str(PE_DIR / "datasets"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    tags_name = "wtags" if args.tags else "wotags"

    essays_df = load_essays(args.data_dir)

    for split in ["train", "test"]:

        data_file = []

        for index, _ in essays_df[essays_df["split"] == split.upper()].iterrows():

            i = index[0]

            question = build_input(essays_df.iloc[i].para_text, tags=args.tags)
            answer = build_answer(essays_df.iloc[i].Essay_AC_types)

            data_file.append( formatting_fct(instruction, question, answer, mode="train") )

        file_path = os.path.join(args.output_dir, f"PE_acc_essay_{tags_name}_{split}.json")
        with open(file_path, 'w') as file:
            json.dump(data_file, file)

        print(f"Saved {len(data_file)} samples to {file_path}")


if __name__ == "__main__":
    main()
