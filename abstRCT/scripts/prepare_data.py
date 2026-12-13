"""Prepare AbstRCT datasets for LLaMA-Factory.

Builds instruction-tuning files (instruction / input / output) from the AbstRCT CSVs
for one task:

  acc    Argument Component Classification
  aric   Argument Relation Identification and Classification
  joint  ACC and ARIC together

Writes abstRCT_<task>_train_neo.json and abstRCT_<task>_test_{neo,gla,mix}.json to the
datasets folder. The aric and joint tasks also save the processed test dataframes
(<split>_df.pkl), which evaluate.py uses to count argument components.

Usage:
    python scripts/prepare_data.py --task acc
"""

import os
import ast
import re
import json
import argparse
import pandas as pd

from pathlib import Path

ABSTRCT_DIR = Path(__file__).resolve().parent.parent

SPLITS = {
    "train_neo": "neo/train.csv",
    "test_neo": "neo/test.csv",
    "test_gla": "gla/test.csv",
    "test_mix": "mix/test.csv",
}

data_dir = str(ABSTRCT_DIR / "data")


# ********** Helper functions **********

def process_aty(x):

    x = x.aty
    x = x.split(" ")
    return x

def get_triplet(x):

    return [x.adu_pos, x.parent_pos, x.afu]

def filter_nones(x):

    ar_l = x.relation_type

    rel_l = [item for item in ar_l if item[2] != 'none']

    return rel_l

def insert_ac_tags(x):

    abstract_text = x.abstract_text
    acs_list = x.acs_list
    ac_types_list = x.ac_types

    
    # for idx, ac in enumerate(acs_list):
    
    counter = 1
    for idx, (ac, ac_type) in enumerate(zip(acs_list, ac_types_list)):

        # if ac != '':
        
        if ac != '' and ac_type != 'none':

            # ac_tags_w_tags = f"<AC> " + ac + f" </AC>"
            
            ac_tags_w_tags = f"""<AC{counter}> """ + ac + f""" </AC{counter}>""" 
            abstract_text = abstract_text.replace(ac, ac_tags_w_tags) 
            counter += 1

    return abstract_text


# ACC: one row per argument component.
def get_dataframe(dataset):

    rct_df = pd.read_csv(os.path.join(data_dir, dataset))

    
    abstract_texts_df = rct_df.fillna('').groupby(["doc_id"]).agg({"text": "".join, "aty": " ".join}).reset_index()
    abstract_acs_df = rct_df.fillna('').groupby('doc_id')['text'].agg(list).reset_index()
    #abstract_ars_df = rct_df.fillna('').groupby('doc_id')['rel_pairs'].agg(list).reset_index()
    #abstract_reltypes_df = rct_df.fillna('').groupby('doc_id')['afu'].agg(list).reset_index()
    
    abstract_texts_df["ac_types"] = abstract_texts_df.apply(lambda x: process_aty(x), axis=1)

    abstract_texts_df.rename(columns={'text': 'abstract_text'}, inplace=True)
    abstract_texts_df.drop(columns=['aty'], inplace=True)

    abstract_acs_df.rename(columns={'text': 'acs_list'}, inplace=True)
    
    df_merged = pd.merge(abstract_texts_df, abstract_acs_df, on='doc_id')

    df_merged["tagged_abstract_text"] = df_merged.apply(lambda x: insert_ac_tags(x), axis=1)

    return df_merged

get_dataframe_acc = get_dataframe


# ARIC / joint: duplicate components dropped, relation triplets attached.
def get_dataframe(dataset):

    rct_df = pd.read_csv(os.path.join(data_dir, dataset))
    rct_df['relation_type'] = rct_df.apply(lambda x: get_triplet(x), axis=1)
    rct_df = rct_df.drop_duplicates(subset=["text"], keep="first")   

    
    abstract_texts_df = rct_df.fillna('').groupby(["doc_id"]).agg({"text": "".join, "aty": " ".join}).reset_index()
    abstract_acs_df = rct_df.fillna('').groupby('doc_id')['text'].agg(list).reset_index()
    abstract_ars_df = rct_df.fillna('').groupby('doc_id')['relation_type'].agg(list).reset_index()
    
    abstract_texts_df["ac_types"] = abstract_texts_df.apply(lambda x: process_aty(x), axis=1)

    abstract_texts_df.rename(columns={'text': 'abstract_text'}, inplace=True)
    abstract_texts_df.drop(columns=['aty'], inplace=True)
    abstract_acs_df.rename(columns={'text': 'acs_list'}, inplace=True)
    
    df_merged_1 = pd.merge(abstract_texts_df, abstract_acs_df, on='doc_id')
    df_merged = pd.merge(df_merged_1, abstract_ars_df, on='doc_id')

    df_merged["tagged_abstract_text"] = df_merged.apply(lambda x: insert_ac_tags(x), axis=1)
    df_merged['relations_list'] = df_merged.apply(lambda x: filter_nones(x), axis=1)

    return df_merged

get_dataframe_relations = get_dataframe


# ********** Prompts **********

def formatting_fct(instruction="", input="", output=""):
    
    prompt_d ={
            
        "instruction": f"""{instruction}""",
        "input": f"""{input}""",
        "output": f"""{output}"""
            
        }
    
    return prompt_d

def build_input(abstract_text):
    
    question = f"""### Here is the abstract text: {abstract_text}"""
    
    return question

def write_instruction(nr_acs):

    results = json.dumps(["component_type (str)"] * nr_acs)

    instruction = f"""### You are an expert in Argument Mining. You are given a text which contains numbered argument components enclosed by <AC></AC> tags. Your task is to classify each argument component in the text as either "Claim" or "Premise". You must return a list of argument component types, strictly of length {nr_acs}, in following JSON format: {{"component_types": {results}}} where each element "component_type (str)" is replaced by either "Claim" or "Premise". 
"""
    
    return instruction

write_instruction_acc = write_instruction


def write_instruction():

    # results = json.dumps(["component_type (str)"] * nr_acs)

    instruction = """### You are an expert in Argument Mining. You are given a biomedical abstract text which contains numbered argument components enclosed by <AC></AC> tags. Your task is to identify argument relations between argument components in the abstract text and classify their relation type as either "support" or "attack". You must return a list of triplets in the following JSON format: {"list_argument_relation_types": [[source AC (int), target AC (int), relation_type (str)], ..., [source AC (int), target AC (int), relation_type (str)]]} where each element "relation_type (str)" is replaced by either "support" or "attack".
"""
    
    return instruction

write_instruction_relations = write_instruction


def build_answer(ac_types):

    ac_types = [label for label in ac_types if label != 'none']
    ac_types = ['Claim' if label == 'MajorClaim' else label for label in ac_types]
    return json.dumps({"component_types": ac_types})

build_answer_acc = build_answer


def build_answer(relation_types):

    #ac_types = [label for label in ac_types if label != 'none']
    #ac_types = ['Claim' if label == 'MajorClaim' else label for label in ac_types]
    return json.dumps({"list_argument_relation_types": relation_types})

build_answer_aric = build_answer


def build_answer(relation_types, ac_types):

    ac_types = [label for label in ac_types if label != 'none']
    ac_types = ['Claim' if label == 'MajorClaim' else label for label in ac_types]
    return json.dumps({"component_types": ac_types, "argument_relations_and_types": relation_types})

build_answer_joint = build_answer


def build_sample(task, row):

    if task == "acc":
        instruction = write_instruction_acc(len([ac for ac in row.ac_types if ac != 'none']))
        answer = build_answer_acc(row.ac_types)
    elif task == "aric":
        instruction = write_instruction_relations()
        answer = build_answer_aric(row.relations_list)
    else:
        instruction = write_instruction_relations()
        answer = build_answer_joint(row.relations_list, row.ac_types)

    question = build_input(row.tagged_abstract_text)

    return formatting_fct(instruction, question, answer)


def main():

    global data_dir

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=["acc", "aric", "joint"])
    parser.add_argument("--data-dir", default=str(ABSTRCT_DIR / "data"), help="Folder with the neo/gla/mix CSVs.")
    parser.add_argument("--output-dir", default=str(ABSTRCT_DIR / "datasets"))
    args = parser.parse_args()

    data_dir = args.data_dir
    os.makedirs(args.output_dir, exist_ok=True)

    get_df = get_dataframe_acc if args.task == "acc" else get_dataframe_relations

    for split, csv_file in SPLITS.items():

        df = get_df(csv_file)

        if args.task != "acc":
            name = "_".join(reversed(split.split("_")))  # e.g. neo_train
            df.to_pickle(os.path.join(args.output_dir, f"{name}_df.pkl"))

        data_file = [build_sample(args.task, df.iloc[i]) for i in range(len(df))]

        file_path = os.path.join(args.output_dir, f"abstRCT_{args.task}_{split}.json")
        with open(file_path, 'w') as file:
            json.dump(data_file, file)

        print(f"Saved {len(data_file)} samples to {file_path}")


if __name__ == "__main__":
    main()
