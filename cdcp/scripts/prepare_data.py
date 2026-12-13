"""Prepare CDCP datasets for LLaMA-Factory.

Downloads the CDCP corpus (DFKI-SLT/cdcp) from the Hugging Face Hub and builds
instruction-tuning files (instruction / input / output) for one task:

  acc    Argument Component Classification
  ari    Argument Relation Identification
  arc    Argument Relation Classification
  joint  ACC, ARI and ARC together

Writes CDCP_<task>_train.json and CDCP_<task>_test.json to the datasets folder.

Usage:
    python scripts/prepare_data.py --task acc
"""

import os
import json
import argparse

from pathlib import Path
from datasets import load_dataset

CDCP_DIR = Path(__file__).resolve().parent.parent


# ********** ACC **********

def write_instruction(nr_acs):

    results = json.dumps(["component_type (str)"] * nr_acs)

    instruction = f"""### You are an expert in Argument Mining. You are given a text which contains numbered argument components enclosed by <AC></AC> tags. Your task is to classify each argument component in the text as either "fact", "policy", "reference", "testimony" or "value". You must return a list of argument component types, strictly of length {nr_acs}, in following JSON format: {{"component_types": {results}}} where each element "component_type (str)" is replaced by either "fact", "policy", "reference", "testimony" or "value". 
"""
    
    return instruction

write_instruction_acc = write_instruction


def formatting_fct(instruction="", input="", output=""):
    
    prompt_d ={
            
        "instruction": f"""{instruction}""",
        "input": f"""{input}""",
        "output": f"""{output}"""
            
        }
    
    return prompt_d

formatting_fct_acc = formatting_fct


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

insert_tags_acc = insert_tags


def get_ac_types(raw_labels):

    
    class_labels = ["fact", "policy", "reference", "testimony", "value"]

    labels = [class_labels[i] for i in raw_labels]
    
    return json.dumps({"component_types": labels})

get_ac_types_acc = get_ac_types


def build_sample_acc(sample):

    sample_text = sample["text"]
    start_l = sample["propositions"]["start"]
    end_l = sample["propositions"]["end"]
    raw_labels = sample["propositions"]["label"]

    instruction = write_instruction_acc(len(raw_labels))
    question = insert_tags_acc(sample_text, start_l, end_l)
    answer = get_ac_types_acc(raw_labels)

    return formatting_fct_acc(instruction, question, answer)


# ********** ARI **********

instruction = """### You are an expert in Argument Mining. You are given a text which contains numbered argument components enclosed by <AC></AC> tags. Your task is to identify argument relations between argument components in the text. You must return a list of pairs in the following JSON format: {"list_argument_relations": [[source AC (int), target AC (int)], ..., [source AC (int), target AC (int)]]}
"""

INSTRUCTION_ARI = instruction


def formatting_fct(instruction="", input="", output="", mode="train"):
    
    prompt_d ={
            
        "instruction": f"""{instruction}""",
        "input": f"""{input}""",
        "output": f"""{output if mode=='train' else ''}"""
            
        }
    
    return prompt_d

formatting_fct_ari = formatting_fct


# ARI numbers argument components from 0.
def insert_tags(text, start_indices, end_indices):

    for i, (start_i, end_i) in enumerate(zip(start_indices, end_indices)):
            
        start_tag = "<AC" + str(i) + ">"
        end_tag = "</AC" + str(i) + ">"
        
        start_idx = start_i + i*(len(start_tag)  + len(end_tag))
        end_idx = end_i + i*(len(start_tag)  + len(end_tag))
        
        text_r = text[start_idx:end_idx]
        new_text = start_tag + text_r + end_tag
        text = text.replace(text_r, new_text)

        question = f"""### Here is the text: {text}"""

    return question

insert_tags_ari = insert_tags


def get_ars(raw_relations):

    sources = raw_relations["head"]
    targets = raw_relations["tail"]
    # raw_labels = raw_relations["label"]
    
    # relation_type_labels = ["evidence", "reason"]

    ars_l = []

    for i in range(len(sources)):

        rel = (sources[i], targets[i])
        ars_l.append(rel)

    return json.dumps({"list_argument_relations": ars_l})


def build_sample_ari(sample):

    sample_text = sample["text"]
    start_l = sample["propositions"]["start"]
    end_l = sample["propositions"]["end"]
    raw_relations = sample["relations"]

    question = insert_tags_ari(sample_text, start_l, end_l)
    answer = get_ars(raw_relations)

    return formatting_fct_ari(INSTRUCTION_ARI, question, answer, mode="train")


# ********** ARC **********

def write_instruction(nr_ars):

    results = json.dumps(["component_type (str)"] * nr_ars)

    instruction = f"""### You are an expert in Argument Mining. You are given a text which contains numbered argument components enclosed by <AC></AC> tags. You are also given a list of pairs of related argument components in the form: [(target AC (int), source AC (int)), (target AC (int), source AC (int)), ..., (target AC (int), source AC (int))]. Your task is to classify each pair of related argument components in the list as either "reason" or "evidence". You must return a list of argument relation types, strictly of length {nr_ars}, in following JSON format: {{"relation_types": {results}}} where each element "relation_type (str)" is replaced by either "reason" or "evidence". 
"""
    
    return instruction

write_instruction_arc = write_instruction


def insert_tags(text, start_indices, end_indices, ar_pairs):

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

        question = f"""### Here is the text: {text}\n### Here is the list of pairs of related argument components in this paragraph: {ar_pairs}"""

    return question

insert_tags_arc = insert_tags


def get_ar_pairs(raw_sources, raw_targets):

    ar_pairs_l = []
    
    for i,j in zip(raw_sources, raw_targets):
        
        ar_pair = [i,j]
        ar_pairs_l.append(ar_pair)

    return ar_pairs_l

def get_ar_types(raw_labels):

    
    relation_labels = ["evidence", "reason"]

    labels = [relation_labels[i] for i in raw_labels]
    
    return json.dumps({"relation_types": labels})


def build_sample_arc(sample):

    sample_text = sample["text"]
    start_l = sample["propositions"]["start"]
    end_l = sample["propositions"]["end"]
    raw_sources = sample['relations']['head']
    raw_targets = sample['relations']['tail']
    raw_relations = sample['relations']['label']

    instruction = write_instruction_arc(len(raw_relations))
    ar_pairs = get_ar_pairs(raw_sources, raw_targets)
    question = insert_tags_arc(sample_text, start_l, end_l, ar_pairs)
    answer = get_ar_types(raw_relations)

    return formatting_fct_acc(instruction, question, answer)


# ********** JOINT **********

def write_instruction(nr_acs):

    results = json.dumps(["component_type (str)"] * nr_acs)

    instruction = f"""### You are an expert in Argument Mining. You are given a text which contains numbered argument components enclosed by <AC></AC> tags. Your task is to classify the argument components in the text as well as to identify and classify argument relations between the argument components. For each argument component, its component_type (str) is either "fact", "policy", "reference", "testimony" or "value". For each argument relation (source_component (int), target_component (int)), its relation_type (str) is either "evidence" or "reason". 

You must return two lists in following JSON format: {{"component_types": [component_type (str), ..., component_type (str)], "argument_relations_and_types": [[source_component (int), target_component (int), relation_type (str)], ..., [source_component (int), target_component (int), relation_type (str)]]}}.

The first list "component_types", strictly of length {nr_acs}, must be in following JSON format: {{"component_types": {results}}} where each element "component_type (str)" is replaced by either "fact", "policy", "reference", "testimony" or "value".

The second list "argument_relations_and_types" must be a list of triplets in the following JSON format: {{"argument_relations_and_types": [[source_component (int), target_component (int), relation_type (str)], ..., [source_component (int), target_component (int), relation_type (str)]]}} where each element "relation_type (str)" is replaced by either "evidence" or "reason".
"""
    
    return instruction

write_instruction_joint = write_instruction


def get_ac_types(raw_class_labels, raw_relations):

    sources = raw_relations['head']
    targets = raw_relations["tail"]
    labels  = raw_relations["label"]
    
    class_labels = ["fact", "policy", "reference", "testimony", "value"]
    relation_labels = ["evidence", "reason"]

    acs_l = [class_labels[i] for i in raw_class_labels]
    
    ars_l = []

    for i in range(len(sources)):

        rel = (sources[i]+1, targets[i]+1, relation_labels[labels[i]])
        ars_l.append(rel)

    # class_labels = [class_labels[i] for i in raw_class_labels]
    # relation_labels = [class_labels[i] for i in raw_relation_labels]
    
    return json.dumps({"component_types": acs_l, "argument_relations_and_types": ars_l})

get_ac_types_joint = get_ac_types


def build_sample_joint(sample):

    sample_text = sample["text"]
    start_l = sample["propositions"]["start"]
    end_l = sample["propositions"]["end"]
    raw_relations = sample["relations"]
    raw_class_labels = sample["propositions"]['label']

    instruction = write_instruction_joint(len(raw_class_labels))
    question = insert_tags_acc(sample_text, start_l, end_l)
    answer = get_ac_types_joint(raw_class_labels, raw_relations)

    return formatting_fct_acc(instruction, question, answer)


BUILDERS = {"acc": build_sample_acc, "ari": build_sample_ari, "arc": build_sample_arc, "joint": build_sample_joint}


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=list(BUILDERS))
    parser.add_argument("--output-dir", default=str(CDCP_DIR / "datasets"))
    parser.add_argument("--cache-dir", default=None, help="Hugging Face datasets cache folder.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cdcp_dataset = load_dataset("DFKI-SLT/cdcp", trust_remote_code=True, cache_dir=args.cache_dir)

    for split in ["train", "test"]:

        data_file = [BUILDERS[args.task](sample) for sample in cdcp_dataset[split]]

        file_path = os.path.join(args.output_dir, f"CDCP_{args.task}_{split}.json")
        with open(file_path, 'w') as file:
            json.dump(data_file, file)

        print(f"Saved {len(data_file)} samples to {file_path}")


if __name__ == "__main__":
    main()
