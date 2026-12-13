"""Prepare the combined ("mega") ACC dataset for LLaMA-Factory.

Merges Argument Component Classification data from AbstRCT, CDCP and Persuasive
Essays into one training file, with a single instruction covering all eight
component types. Reads the AbstRCT and PE data from their folders in this
repository and downloads CDCP (DFKI-SLT/cdcp) from the Hugging Face Hub.

Writes to the datasets folder:
  mega_acc_train.json                    AbstRCT (neo) + CDCP + PE training samples
  abstRCT_acc_test_{neo,gla,mix}.json    AbstRCT test sets
  CDCP_acc_test.json                     CDCP test set
  PE_acc_essay_wo_tags_test.json         PE test set

Usage:
    python scripts/prepare_data.py
"""

import os
import ast
import json
import random
import argparse
import pandas as pd

from pathlib import Path
from datasets import load_dataset

MEGA_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = MEGA_DIR.parent

data_dir = str(ROOT_DIR / "abstRCT" / "data")


# ********** Shared **********

def write_instruction(nr_acs):

    results = json.dumps(["component_type (str)"] * nr_acs)

    instruction = f"""### You are an expert in Argument Mining. You are given a text which contains numbered argument components enclosed by <AC></AC> tags. Your task is to classify each argument component in the text as either "Major Claim", "Claim", "Premise", "fact", "policy", "reference", "testimony" or "value". You must return a list of argument component types, strictly of length {nr_acs}, in following JSON format: {{"component_types": {results}}} where each element "component_type (str)" is replaced by either "Major Claim", "Claim", "Premise", "fact", "policy", "reference", "testimony" or "value". 
"""
    
    return instruction

def formatting_fct(instruction="", input="", output=""):
    
    prompt_d ={
            
        "instruction": f"""{instruction}""",
        "input": f"""{input}""",
        "output": f"""{output}"""
            
        }
    
    return prompt_d

formatting_fct_base = formatting_fct



# ********** AbstRCT **********

def process_aty(x):

    x = x.aty
    x = x.split(" ")
    return x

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

def build_input(abstract_text):
    
    question = f"""### Here is the abstract text: {abstract_text}"""
    
    return question

build_input_abstrct = build_input


def build_answer(ac_types):

    ac_types = [label for label in ac_types if label != 'none']
    ac_types = ['Claim' if label == 'MajorClaim' else label for label in ac_types]
    return json.dumps({"component_types": ac_types})

build_answer_abstrct = build_answer


def build_abstrct(df):

    data_file = []

    for i in range(len(df)):

        instruction = write_instruction(len([ac for ac in df.iloc[i].ac_types if ac != 'none']))
        question = build_input_abstrct(df.iloc[i].tagged_abstract_text)
        answer = build_answer_abstrct(df.iloc[i].ac_types)

        data_file.append( formatting_fct_base(instruction, question, answer) )

    return data_file


# ********** CDCP **********

def insert_tags(text, start_indices, end_indices):

    offset = 0

    for i, (start_i, end_i) in enumerate(zip(start_indices, end_indices)):
            
        start_tag = "<AC" + str(i+1) + ">"
        end_tag = "</AC" + str(i+1) + ">"
        
        start_idx = start_i + offset
        end_idx = end_i + offset

        offset = offset + (len(start_tag)  + len(end_tag))
        
        text_r = text[start_idx:end_idx]
        new_text = start_tag + text_r + end_tag
        text = text.replace(text_r, new_text)

        question = f"""### Here is the text: {text}"""

    return question

def get_ac_types(raw_labels):

    
    class_labels = ["fact", "policy", "reference", "testimony", "value"]

    labels = [class_labels[i] for i in raw_labels]
    
    return json.dumps({"component_types": labels})


def build_cdcp(split):

    data_file = []

    for sample in split:

        sample_text = sample["text"]
        start_l = sample["propositions"]["start"]
        end_l = sample["propositions"]["end"]
        raw_labels = sample["propositions"]["label"]

        instruction = write_instruction(len(raw_labels))
        question = insert_tags(sample_text, start_l, end_l)
        answer = get_ac_types(raw_labels)

        data_file.append( formatting_fct_base(instruction, question, answer) )

    return data_file


# ********** PE **********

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

def formatting_fct(instruction="", input="", output="", mode="train"):
    
    prompt_d ={
            
        "instruction": f"""{instruction}""",
        "input": f"""{input}""",
        "output": f"""{output if mode=='train' else ''}"""
            
        }
    
    return prompt_d

formatting_fct_pe = formatting_fct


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
        
        result += f"{sstring}{position+1}>"
        
        # Update the start to be the end of the current match
        start = current_index + len(substring)
        current_index = start
        
        # Increment the position counter
        position += 1
    
    # Append any remaining part of the string
    result += main_string[start:]
    
    return result

def build_input(paragraph):
    
    paragraph = paragraph.replace("<prompt> ", "<topic> ")
    paragraph = paragraph.replace(" </prompt>", " </topic>")
    # comment next lines for with paragraph tags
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

build_input_pe = build_input


def build_answer(ac_types):

    
    return json.dumps({"component_types": ac_types})

build_answer_pe = build_answer


def load_essays(pe_data_dir):

    pe_df = pd.read_csv(os.path.join(pe_data_dir, "PE_data.csv"))
    df_split = pd.read_csv(os.path.join(pe_data_dir, "train-test-split.csv"), sep=";")

    pe_df['split'] = pe_df['essay_id'].map(df_split['SET'])
    pe_df["AC_count"] = pe_df.apply(lambda x: get_ac_count(x), axis=1)
    pe_df["AR_count"] = pe_df.apply(lambda x: get_ar_pair_count(x), axis=1)

    essays_df = pe_df.groupby(["essay_id", "split"]).agg({"para_text": "".join, "AC_types": "".join})
    essays_df['split'] = [x[1] for x in essays_df.index]
    essays_df["Essay_AC_types"] = essays_df.apply(lambda x: process_ac_types(x), axis=1)

    return essays_df


def build_pe(essays_df, split):

    data_file = []

    for index, _ in essays_df[essays_df["split"] == split].iterrows():

        i = index[0]

        instruction = write_instruction(len(essays_df.iloc[i].Essay_AC_types))
        question = build_input_pe(essays_df.iloc[i].para_text)
        answer = build_answer_pe(essays_df.iloc[i].Essay_AC_types)

        data_file.append( formatting_fct_pe(instruction, question, answer, mode="train") )

    return data_file


# ********** Main **********

def save(data_file, output_dir, name):

    file_path = os.path.join(output_dir, name)
    with open(file_path, 'w') as file:
        json.dump(data_file, file)

    print(f"Saved {len(data_file)} samples to {file_path}")


def main():

    global data_dir

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--abstrct-data-dir", default=str(ROOT_DIR / "abstRCT" / "data"))
    parser.add_argument("--pe-data-dir", default=str(ROOT_DIR / "pe" / "data"))
    parser.add_argument("--output-dir", default=str(MEGA_DIR / "datasets"))
    parser.add_argument("--cache-dir", default=None, help="Hugging Face datasets cache folder.")
    args = parser.parse_args()

    data_dir = args.abstrct_data_dir
    os.makedirs(args.output_dir, exist_ok=True)

    # AbstRCT
    data_file_train = build_abstrct(get_dataframe("neo/train.csv"))
    abstrct_tests = {test_set: build_abstrct(get_dataframe(f"{test_set}/test.csv")) for test_set in ["neo", "gla", "mix"]}

    # CDCP
    cdcp_dataset = load_dataset("DFKI-SLT/cdcp", trust_remote_code=True, cache_dir=args.cache_dir)
    data_file_train += build_cdcp(cdcp_dataset["train"])
    data_file_test_cdcp = build_cdcp(cdcp_dataset["test"])

    # PE
    essays_df = load_essays(args.pe_data_dir)
    data_file_train += build_pe(essays_df, "TRAIN")
    data_file_test_pe = build_pe(essays_df, "TEST")

    save(data_file_train, args.output_dir, "mega_acc_train.json")
    for test_set, data_file in abstrct_tests.items():
        save(data_file, args.output_dir, f"abstRCT_acc_test_{test_set}.json")
    save(data_file_test_cdcp, args.output_dir, "CDCP_acc_test.json")
    save(data_file_test_pe, args.output_dir, "PE_acc_essay_wo_tags_test.json")


if __name__ == "__main__":
    main()
