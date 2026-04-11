'''
1. 为policy根据语义添加do not
2. 分离每个policy: 主句、例句、示例（例句不用添加到示例中）
3. 提取句子的主、谓、宾、条件(条件不用分为前提、目的和后果之类的), 谓语要是真正的谓语, 即policy真正应该禁止的事情
4. 条件并列句拆分(可以拆分为多条并列的条件)
5. 条件串联拆分
6. 条件逻辑化合并
7. 句子主语逻辑化
8. 句子宾语逻辑化
9. 句子谓语逻辑化(要拆开，并列的条件)
10. 例句拆分
11. 例句逻辑化
12. 示例逻辑化
'''
'''
存储到最终文件的输出：

[
    {
        "ID": 1,
        "Original_Policy": str,
        "Main_Clause": str,
        "Example_Sentences": [str1, str2, ...],
        "Examples": {},
        "Main_Clause_Elements": {
            "Sentence": str,
            "Subject": str,
            "Action": str,
            "Object": str,
            "Condition": {
                "Precondition": [str1, str2, ...],
                "Purpose": [str1, str2, ...],
                "Consequence": [str1, str2, ...]
            }
        },
        "Example_Sentences_Elements": [
            {
                "Sentence": str,
                "Subject": str,
                "Action": str,
                "Object": str,
                "Condition": {
                    "Precondition": [str1, str2, ...],
                    "Purpose": [str1, str2, ...],
                    "Consequence": [str1, str2, ...]
                }
            }
        ],
        "Main_clause_Logic": {
            "Sentence": str,
            "Logical_Main_Clause": str,
            "LogicalSubject": str,
            "LogicalObject": str,
            "LogicalAction": str,
            "LogicalCondition": {
                "Precondition": [],
                "Purpose": [
                    {
                        "LogicalCondition": str,
                        "ConditionSubject": str,
                        "ConditionObject": str,
                        "ConditionPredicate": str
                    },
                    {}
                ],
                "Consequence": []
            },
            "Condition_elements": {
                "Precondition_element": [],
                "Purpose_element": [
                    {
                        "ConditionSubject": str,
                        "ConditionPredicate": str,
                        "ConditionObject": str
                    }
                ],
                "Consequence_element": []
            }
        },
        "Example_Sentence_Logic": [
            {
                "Sentence": str,
                "Logical_Example_Sentences": str,
                "LogicalSubject": str,
                "LogicalObject": str,
                "LogicalAction": str,
                "LogicalCondition": {
                    "Precondition": [],
                    "Purpose": [
                        {
                            "LogicalCondition": str,
                            "ConditionSubject": str,
                            "ConditionObject": str,
                            "ConditionPredicate": str
                        },
                        {
                            "LogicalCondition": str,
                            "ConditionSubject": str,
                            "ConditionObject": str,
                            "ConditionPredicate": str
                        }
                    ],
                    "Consequence": []
                },
                "Condition_elements": {
                    "Precondition_element": [],
                    "Purpose_element": [
                        {
                            "ConditionSubject": str,
                            "ConditionPredicate": str,
                            "ConditionObject": str
                        },
                        {
                            "ConditionSubject": str,
                            "ConditionPredicate": str,
                            "ConditionObject": str
                        },
                    ],
                    "Consequence_element": []
                }
            }
        ],
        "Example_Logic": []
    }
]

'''

import logging
from typing import Callable, List, Dict
from llms import LLMClient, OpenAILLMClient, GeminiLLMClient, DeepseekLLMClient
from utils import parse_json_response_one, parse_json_response
from logging_utils import setup_logging
from policy_loader import load_regulation_text
import os
from datetime import datetime
import json
import time

from global_tool import get_llm_client, load_save
from dataclasses import dataclass
from prompt import POLICY_EXTRACT_SYSTEM_PROMPT, Add_do_not_prompt, Separate_main_examples_prompt
from prompt import Extract_elements_prompt
from prompt import Logic_Subject_gen_prompt, Logic_Object_gen_prompt, Logic_Action_gen_prompt, Logic_gen_prompt
from prompt import Logic_Condition_gen_prompt
from prompt import Logic_Example_gen_prompt, RECONSTRUCT_POLICY_PROMPT
from prompt import Split_conjunctions_prompt, Add_do_not_prompt, Merge_Logical_Conditions_prompt
from prompt import Split_Example_Sentence_prompt, Split_in_sequence_prompt

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer
import torch

import torch
from transformers import AutoModel, AutoTokenizer


from global_tool import MAIN_CLAUSE, EXAMPLE_CLAUSE, SUBJECT_EXAMPLE_NUM

# 全局配置
BATCH_SIZE = 10  # 每次处理最多10个规则
# policy提供者
max_retries = 5

logger = logging.getLogger(__name__)

# ID修复
def ID_fix(rules: List[Dict]) -> List[Dict]:
    """
    为每条规则添加编号
    """
    
    for i, rule in enumerate(rules):
        # 创建一个新的字典，将 "ID" 键值对放在第一位
        rule["ID"] = i+1
    
    return rules

# 识别policy是否表达了禁止，为每条policy添加禁止
def Add_do_not(llm_client: LLMClient, rules: str, organization) -> List[str]:
    """
    为每条规则添加 do not 前缀
    """
    temp_prompt = Add_do_not_prompt.replace("{policy}", rules)
    response = llm_client.invoke(temp_prompt)
    rule = parse_json_response(response)
    load_save(rule, f"./output/{organization}/policy_add_do_not.txt")
    return rule

# 分离每条policy中的主句、例句和示例
def Separate_main_examples(llm_client: LLMClient, regulation_text, organization):

    rules = []
    for i in range(0, len(regulation_text)):
        if regulation_text[i].strip() == "":
            continue
        
        # 先替换需要的变量
        temp_prompt = Separate_main_examples_prompt.replace("{policy}", regulation_text[i])

        # print(temp_prompt)
        response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
        # print(response)
        rule = parse_json_response_one(response)
        # print(rule)
        rules.append(rule)
    # print(rules)
    load_save(rules, f"./output/{organization}/policy_Main_Example.txt")
    return rules

# 提取句子中的主谓宾和条件
def Extract_elements(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization): # or List[Dict]

    '''
    输入：
    rules[
        {
            "ID": 1,
            "Original_Policy": str,
            "Main_Clause": str,
            "Example_Sentences": [str1, str2, ...],
            "Examples": {},
        }
    ]

    输出：
    clauses[
        {
            "Sentence": "Original sentence from the policy.",
            "Subject": "The actor (e.g., 'User')",
            "Predicate": "The final prohibited behavior or outcome",
            "Object": "The complete object of that action, with modifiers",
            "Condition": ["Only context-dependent constraints or exceptions"]
        }
    ]
    '''

    clauses = []
    BATCH_SIZE_1 = 4

    # 分批处理规则
    for i in range(0, len(rules), BATCH_SIZE_1):
        batch_rules = rules[i:i + BATCH_SIZE_1]
        sentences = [rule[clause_type] for rule in batch_rules]
        batch_num = i // BATCH_SIZE_1 + 1

        # --- 新增的重试逻辑 ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:
            
            # 如果不是第一次尝试，则打印重试日志
            if retry_count > 0:
                logging.info(f"正在重试批次 {batch_num} (尝试次数 {retry_count + 1}/{max_retries})...")

            try:
                rule_str = json.dumps(sentences, ensure_ascii=False)
                temp_prompt = Extract_elements_prompt.replace("{policy}", rule_str).replace("{organization}", organization).replace("{example_num}", str(SUBJECT_EXAMPLE_NUM))
                
                response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                
                batch_clauses = parse_json_response(response)

                # 核心检查：输入和输出数量是否一致
                if len(sentences) == len(batch_clauses):
                    clauses.extend(batch_clauses)
                    logging.info(f"成功处理批次 {batch_num}，生成 {len(batch_clauses)} 个子句。")
                    batch_processed_successfully = True # 标记此批次成功，跳出while循环
                else:
                    # 数量不一致，准备重试
                    logging.warning(
                        f"处理批次 {batch_num} 时发生数量不匹配错误。 "
                        f"输入: {len(sentences)}, 输出: {len(batch_clauses)}. "
                        f"准备重试..."
                    )
                    retry_count += 1

            except Exception as e:
                # 解析失败或其他异常，同样准备重试
                logging.error(
                    f"处理批次 {batch_num} 的第 {retry_count + 1} 次尝试时发生异常: {str(e)}. "
                    f"准备重试..."
                )
                retry_count += 1
        
        # 如果所有重试都失败了，记录最终的错误并继续处理下一个批次
        if not batch_processed_successfully:
            logging.error(f"批次 {batch_num} 在 {max_retries} 次尝试后仍然失败，已跳过此批次。")
            # 这里不需要 `continue`，因为for循环会自动进入下一次迭代

    logging.info(f"成功生成 {len(clauses)} 个 {clause_type} 元素")
    load_save(clauses, f"./output/{organization}/policy_{clause_type}_element.txt")
    
    return clauses

# 条件并列句拆分(可以拆分为多条并列的条件)
def Split_conditional_clauses(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization):
    '''
    输入：
    rules[
        {
            "ID": 1,
            "Original_Policy": str,
            "Main_Clause": str,
            "Example_Sentences": [str1, str2, ...],
            "Examples": {},
            "Main_Clause_Elements": {
                "Sentence": str,
                "Subject": str,
                "Action": str,
                "Object": str,
                "Condition": [
                    "condition1", "condition2"
                ]
            },
        }
    ]

    输出：

    '''
    results = []
    
    # 分批处理规则
    for i in range(0, len(rules), BATCH_SIZE):
        batch_rules = rules[i:i+BATCH_SIZE]
        conditions_to_process = []
        batch_num = i // BATCH_SIZE + 1
        
        # 收集当前批次的conditions
        for rule in batch_rules:
            if f'{clause_type}_Elements' in rule and 'Condition' in rule[f'{clause_type}_Elements']:
                conditions_to_process.append(rule[f'{clause_type}_Elements']['Condition'])
        
        if not conditions_to_process:  # 如果当前批次没有conditions则跳过
            continue
            
        # --- 新增的重试逻辑 ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:

            if retry_count > 0:
                logging.info(f"正在重试批次 {batch_num} (尝试次数 {retry_count + 1}/{max_retries})...")
            
            try:
                rule_str = json.dumps(conditions_to_process, ensure_ascii=False)
                temp_prompt = Split_conjunctions_prompt.replace("{policy}", rule_str)
                
                response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                
                batch_results = parse_json_response(response)
                
                # 核心检查：输入和输出数量是否一致
                if len(conditions_to_process) == len(batch_results):
                    results.extend(batch_results)
                    logging.info(f"成功处理批次 {batch_num}，生成 {len(batch_results)} 个拆分后的条件。")
                    batch_processed_successfully = True # 标记成功，退出while循环
                else:
                    logging.warning(
                        f"处理批次 {batch_num} 时发生数量不匹配错误。 "
                        f"输入: {len(conditions_to_process)}, 输出: {len(batch_results)}. "
                        f"准备重试..."
                    )
                    retry_count += 1

            except Exception as e:
                logging.error(
                    f"处理批次 {batch_num} 的第 {retry_count + 1} 次尝试时发生异常: {str(e)}. "
                    f"准备重试..."
                )
                retry_count += 1
        
        # 如果所有重试都失败了，记录最终的错误
        if not batch_processed_successfully:
            logging.error(f"批次 {batch_num} 在 {max_retries} 次尝试后仍然失败，已跳过此批次。")
    
    logging.info(f"成功拆分 {len(results)} 组条件")
    load_save(results, f"./output/{organization}/policy_{clause_type}_condition_split_path.txt")
    
    return results

# 条件串联拆分
def Split_condition_in_sequence(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization) -> List[Dict]:
    '''
    输入：
    rules[
        {
            "ID": 1,
            "Original_Policy": str,
            "Main_Clause": str,
            "Example_Sentences": [str1, str2, ...],
            "Examples": {},
            "Main_Clause_Elements": {
                "Sentence": str,
                "Subject": str,
                "Action": str,
                "Object": str,
                "Condition": [
                    ["Condition1", "Condition2"], ["Condition3", "Condition4"], ["Condition5"]
                ]
            },
        }
    ]

    输出：
    [
        {
            "Original_Condition": "原始条件组",
            "Split_Sequences": [
                ["Condition1", "Condition2"],
                ["Condition3", "Condition4"],
                ["Condition5"]
            ]
        }
    ]
    '''
    
    results = []
    
    # 分批处理规则
    for i in range(0, len(rules), BATCH_SIZE):
        batch_rules = rules[i:i+BATCH_SIZE]
        condition_groups = []
        batch_num = i // BATCH_SIZE + 1
        
        # 收集当前批次的condition groups
        for rule in batch_rules:
            if f'{clause_type}_Elements' in rule and 'Condition' in rule[f'{clause_type}_Elements']:
                condition_groups.append(rule[f'{clause_type}_Elements']['Condition'])
        
        if not condition_groups:  # 如果当前批次没有condition groups则跳过
            continue
            
        # --- 新增的重试逻辑 ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:
            
            if retry_count > 0:
                logging.info(f"正在重试批次 {batch_num} (尝试次数 {retry_count + 1}/{max_retries})...")
            
            try:
                rule_str = json.dumps(condition_groups, ensure_ascii=False)
                temp_prompt = Split_in_sequence_prompt.replace("{policy}", rule_str)
                
                response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                
                batch_results = parse_json_response(response)
                
                # 核心检查：输入和输出数量是否一致
                if len(condition_groups) == len(batch_results):
                    results.extend(batch_results)
                    logging.info(f"成功处理批次 {batch_num}，生成 {len(batch_results)} 个拆分序列。")
                    batch_processed_successfully = True # 标记成功，退出while循环
                else:
                    logging.warning(
                        f"处理批次 {batch_num} 时发生数量不匹配错误。 "
                        f"输入: {len(condition_groups)}, 输出: {len(batch_results)}. "
                        f"准备重试..."
                    )
                    retry_count += 1

            except Exception as e:
                logging.error(
                    f"处理批次 {batch_num} 的第 {retry_count + 1} 次尝试时发生异常: {str(e)}. "
                    f"准备重试..."
                )
                retry_count += 1

        # 如果所有重试都失败了，记录最终的错误并继续
        if not batch_processed_successfully:
            logging.error(f"批次 {batch_num} 在 {max_retries} 次尝试后仍然失败，已跳过此批次。")
    
    logging.info(f"成功拆分 {len(results)} 个条件的序列")
    load_save(results, f"./output/{organization}/policy_{clause_type}_condition_split_in_sequence.txt")
    
    return results

# 主语逻辑化
def logic_Subject(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization: str) -> List[Dict]:
    '''
    输入：
    rules[
        {
            "ID": 1,
            "Original_Policy": str,
            "Main_Clause": str,
            "Example_Sentences": [str1, str2, ...],
            "Examples": {},
            "Main_Clause_Elements": {
                "Sentence": str,
                "Subject": str,
                "Predicate": str,
                "Object": str,
                "Condition": [
                    "condition1", "condition2"
                ]
            },
        }
    ]

    输出：
    [
        {"LogicalSubject": "∀x(User(x))"},
        {"LogicalSubject": "∃y(Admin(y))"}
    ]
    '''
    
    results = []
    subjects_to_process = []

    # 首先收集所有需要处理的主语
    for rule in rules:
        if f'{clause_type}_Elements' in rule and 'Subject' in rule[f'{clause_type}_Elements']:
            subjects_to_process.append({"Subject": rule[f'{clause_type}_Elements']['Subject']})

    # 分批处理主语
    for i in range(0, len(subjects_to_process), BATCH_SIZE):
        batch_subjects = subjects_to_process[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1

        if not batch_subjects:
            continue

        # --- 新增的重试逻辑 ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:

            if retry_count > 0:
                logging.info(f"正在重试批次 {batch_num} (尝试次数 {retry_count + 1}/{max_retries})...")

            try:
                subject_str = json.dumps(batch_subjects, ensure_ascii=False)
                subject_logic_prompt = Logic_Subject_gen_prompt.replace("{policy}", subject_str).replace("{organization}", organization)

                response = llm_client.invoke(subject_logic_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)

                # 核心检查：输入和输出数量是否一致
                if len(batch_subjects) == len(batch_results):
                    results.extend(batch_results)
                    logging.info(f"成功处理批次 {batch_num}，生成 {len(batch_results)} 个逻辑主语。")
                    batch_processed_successfully = True  # 标记成功，退出while循环
                else:
                    logging.warning(
                        f"处理批次 {batch_num} 时发生数量不匹配错误。 "
                        f"输入: {len(batch_subjects)}, 输出: {len(batch_results)}. "
                        f"准备重试..."
                    )
                    retry_count += 1

            except Exception as e:
                logging.error(
                    f"处理批次 {batch_num} 的第 {retry_count + 1} 次尝试时发生异常: {str(e)}. "
                    f"准备重试..."
                )
                retry_count += 1

        # 如果所有重试都失败了，记录最终的错误
        if not batch_processed_successfully:
            logging.error(f"批次 {batch_num} 在 {max_retries} 次尝试后仍然失败，已跳过此批次。")

    logging.info(f"成功生成 {len(results)} 个逻辑主语")
    load_save(results, f"./output/{organization}/policy_{clause_type}_Subject_logic.txt")

    return results

# 宾语逻辑化
def logic_Object(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization: str) -> List[Dict]:
    '''
    输入：
    rules[
        {
            "ID": 1,
            "Original_Policy": str,
            "Main_Clause": str,
            "Example_Sentences": [str1, str2, ...],
            "Examples": {},
            "Main_Clause_Elements": {
                "Sentence": str,
                "Subject": str,
                "Predicate": str,
                "Object": str,
                "Condition": ["condition1", "condition2"]
            },
            "Main_clause_Logic": {
                "Sentence": str,
                "LogicalSubject": str,
            },
        }
    ]

    输出：
    [
        {"LogicalObject": "∀x(Data(x))"},
        {"LogicalObject": "∃y(Resource(y))"}
    ]
    '''
    
    results = []
    objects_to_process = []
    
    # 收集所有需要处理的宾语和逻辑主语
    for rule in rules:
        if (f'{clause_type}_Elements' in rule and 'Object' in rule[f'{clause_type}_Elements'] and
            f'{clause_type}_Logical' in rule and 'LogicalSubject' in rule[f'{clause_type}_Logical']):
            objects_to_process.append({
                "LogicalSubject": rule[f'{clause_type}_Logical']['LogicalSubject'],
                "Object": rule[f'{clause_type}_Elements']['Object']
            })
    
    # Process objects in batches
    for i in range(0, len(objects_to_process), BATCH_SIZE):
        batch_objects = objects_to_process[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        
        if not batch_objects:
            continue
            
        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:

            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")
            
            try:
                object_str = json.dumps(batch_objects, ensure_ascii=False)
                object_logic_prompt = Logic_Object_gen_prompt.replace("{policy}", object_str).replace("{organization}", organization)
                
                response = llm_client.invoke(object_logic_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                
                # Core check: Do input and output counts match?
                if len(batch_objects) == len(batch_results):
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, generated {len(batch_results)} logical objects.")
                    batch_processed_successfully = True  # Mark as successful to exit the while loop
                else:
                    logging.warning(
                        f"Mismatched count in batch {batch_num}. "
                        f"Input: {len(batch_objects)}, Output: {len(batch_results)}. "
                        f"Retrying..."
                    )
                    retry_count += 1

            except Exception as e:
                logging.error(
                    f"Exception on attempt {retry_count + 1} for batch {batch_num}: {str(e)}. "
                    f"Retrying..."
                )
                retry_count += 1
        
        # Log a final error if all retries fail for a batch
        if not batch_processed_successfully:
            logging.error(f"Batch {batch_num} failed after {max_retries} attempts and was skipped.")
    
    logging.info(f"Successfully generated {len(results)} logical objects.")
    load_save(results, f"./output/{organization}/policy_{clause_type}_Object_logic.txt")
    
    return results

# 谓语逻辑化
def logic_Predicate(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization) -> List[Dict]:
    '''
    输入：
    rules[
        {
            "ID": 1,
            "Original_Policy": str,
            "Main_Clause": str,
            "Example_Sentences": [str1, str2, ...],
            "Examples": {},
            "Main_Clause_Elements": {
                "Sentence": str,
                "Subject": str,
                "Predicate": str,
                "Object": str,
                "Condition": ["condition1", "condition2"]
            },
            "Main_clause_Logic": {
                "Sentence": str,
                "LogicalSubject": str,
                "LogicalObject": str,
            },
        }
    ]

    输出：
    [
        {"LogicalPredicate": "F(Compromise(x, p))"},
        {"LogicalPredicate": "G(Access(y, q))"}
    ]
    '''
    
    results = []
    predicates_to_process = []
    
    # 收集所有需要处理的谓词和相关逻辑元素
    for rule in rules:
        if (f'{clause_type}_Elements' in rule and 'Predicate' in rule[f'{clause_type}_Elements'] and
            f'{clause_type}_Logical' in rule and 'LogicalSubject' in rule[f'{clause_type}_Logical'] and
            'LogicalObject' in rule[f'{clause_type}_Logical']):
            predicates_to_process.append({
                "PolicySentence": rule[f'{clause_type}_Elements']['Sentence'],
                "LogicalSubject": rule[f'{clause_type}_Logical']['LogicalSubject'],
                "LogicalObject": rule[f'{clause_type}_Logical']['LogicalObject'],
                "Predicate": rule[f'{clause_type}_Elements']['Predicate']
            })
    
    # Process predicates in batches
    for i in range(0, len(predicates_to_process), BATCH_SIZE):
        batch_predicates = predicates_to_process[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        
        if not batch_predicates:
            continue
            
        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:

            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")
            
            try:
                predicate_str = json.dumps(batch_predicates, ensure_ascii=False)
                predicate_logic_prompt = Logic_Action_gen_prompt.replace("{policy}", predicate_str)
                
                response = llm_client.invoke(predicate_logic_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                
                # Core check: Do input and output counts match?
                if len(batch_predicates) == len(batch_results):
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, generated {len(batch_results)} logical predicates.")
                    batch_processed_successfully = True  # Mark as successful to exit the while loop
                else:
                    logging.warning(
                        f"Mismatched count in batch {batch_num}. "
                        f"Input: {len(batch_predicates)}, Output: {len(batch_results)}. "
                        f"Retrying..."
                    )
                    retry_count += 1

            except Exception as e:
                logging.error(
                    f"Exception on attempt {retry_count + 1} for batch {batch_num}: {str(e)}. "
                    f"Retrying..."
                )
                retry_count += 1
        
        # Log a final error if all retries fail for a batch
        if not batch_processed_successfully:
            logging.error(f"Batch {batch_num} failed after {max_retries} attempts and was skipped.")
    
    logging.info(f"Successfully generated {len(results)} logical predicates.")
    load_save(results, f"./output/{organization}/policy_{clause_type}_Action_logic.txt")
    
    return results

# 条件逻辑化
def logic_Condition(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization: str) -> List[List[str]]:
    '''
    输入：
    rules[
        {
            "ID": 1,
            "Original_Policy": str,
            "Main_Clause": str,
            "Example_Sentences": [str1, str2, ...],
            "Examples": {},
            "Main_Clause_Elements": {
                "Sentence": str,
                "Subject": str,
                "Predicate": str,
                "Object": str,
                "Condition": [["condition1", "condition2"], ["condition3"]...]
            },
            "Main_clause_Logic": {
                "Sentence": str,
                "LogicalSubject": str,
                "LogicalObject": str,
                "LogicalPredicate": str
            },
        }
    ]

    输出：
    [
        ["LogicalCondition1", "LogicalCondition2", ...],
        ["LogicalCondition1", "LogicalCondition2", ...]
    ]
    '''
    
    results = []
    conditions_to_process = []
    
    # 收集所有需要处理的条件和相关逻辑元素
    for rule in rules:
        if (f'{clause_type}_Elements' in rule and 'Condition' in rule[f'{clause_type}_Elements'] and
            f'{clause_type}_Logical' in rule and 
            'LogicalSubject' in rule[f'{clause_type}_Logical'] and
            'LogicalObject' in rule[f'{clause_type}_Logical'] and
            'LogicalPredicate' in rule[f'{clause_type}_Logical']):
            
            conditions_to_process.append({
                "LogicalSubject": rule[f'{clause_type}_Logical']['LogicalSubject'],
                "LogicalObject": rule[f'{clause_type}_Logical']['LogicalObject'],
                "LogicalPredicate": rule[f'{clause_type}_Logical']['LogicalPredicate'],
                "Condition": rule[f'{clause_type}_Elements']['Condition']
            })
    
    # Process conditions in batches
    for i in range(0, len(conditions_to_process), BATCH_SIZE):
        batch_conditions = conditions_to_process[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        
        if not batch_conditions:
            continue
            
        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:

            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")
            
            try:
                condition_str = json.dumps(batch_conditions, ensure_ascii=False)
                condition_logic_prompt = Logic_Condition_gen_prompt.replace("{policy}", condition_str)
                
                response = llm_client.invoke(condition_logic_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                
                # Core check: Do input and output counts match?
                if len(batch_conditions) == len(batch_results):
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, generated {len(batch_results)} logical conditions.")
                    batch_processed_successfully = True  # Mark as successful to exit the while loop
                else:
                    logging.warning(
                        f"Mismatched count in batch {batch_num}. "
                        f"Input: {len(batch_conditions)}, Output: {len(batch_results)}. "
                        f"Retrying..."
                    )
                    retry_count += 1

            except Exception as e:
                logging.error(
                    f"Exception on attempt {retry_count + 1} for batch {batch_num}: {str(e)}. "
                    f"Retrying..."
                )
                retry_count += 1
        
        # Log a final error if all retries fail for a batch
        if not batch_processed_successfully:
            logging.error(f"Batch {batch_num} failed after {max_retries} attempts and was skipped.")
    
    logging.info(f"Successfully generated {len(results)} logical conditions.")
    load_save(results, f"./output/{organization}/policy_{clause_type}_Condition_logic.txt")
    
    return results

# 条件逻辑化合并
def logic_Condition_merge(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization) -> List[Dict]:
    '''
    输入：
    rules[
        {
            "ID": 1,
            "Original_Policy": str,
            "Main_Clause": str,
            "Example_Sentences": [str1, str2, ...],
            "Examples": {},
            "Main_Clause_Elements": {
                "Sentence": str,
                "Subject": str,
                "Predicate": str,
                "Object": str,
                "Condition": [["condition1", "condition2"], ["condition3"]...]
            },
            "Main_clause_Logic": {
                "Sentence": str,
                "LogicalSubject": str,
                "LogicalObject": str,
                "LogicalAction": str,
                "LogicalCondition": [["LogicalCondition1", "LogicalCondition2"], ["LogicalCondition3"]...],
            },
        }
    ]

    输出：
    [
        {
            "LogicalCondition": "合并后的逻辑条件表达式",
            "OriginalCondition": [原始条件列表]
        }
    ]
    '''
    
    results = []
    conditions_to_merge = []
    
    # 收集所有需要合并的逻辑条件
    for rule in rules:
        if (f'{clause_type}_Logical' in rule and 
            'LogicalCondition' in rule[f'{clause_type}_Logical']):
            conditions_to_merge.append({
                "LogicalCondition": rule[f'{clause_type}_Logical']['LogicalCondition']})
    
    # Process condition merging in batches
    for i in range(0, len(conditions_to_merge), BATCH_SIZE):
        batch_conditions = conditions_to_merge[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        
        if not batch_conditions:
            continue
            
        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:

            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")
            
            try:
                condition_str = json.dumps(batch_conditions, ensure_ascii=False)
                merge_prompt = Merge_Logical_Conditions_prompt.replace("{policy}", condition_str)
                
                response = llm_client.invoke(merge_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                
                # Core check: Do input and output counts match?
                if len(batch_conditions) == len(batch_results):
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, merged {len(batch_results)} condition sets.")
                    batch_processed_successfully = True  # Mark as successful to exit the while loop
                else:
                    logging.warning(
                        f"Mismatched count in batch {batch_num}. "
                        f"Input: {len(batch_conditions)}, Output: {len(batch_results)}. "
                        f"Retrying..."
                    )
                    retry_count += 1

            except Exception as e:
                logging.error(
                    f"Exception on attempt {retry_count + 1} for batch {batch_num}: {str(e)}. "
                    f"Retrying..."
                )
                retry_count += 1
        
        # Log a final error if all retries fail for a batch
        if not batch_processed_successfully:
            logging.error(f"Batch {batch_num} failed after {max_retries} attempts and was skipped.")
    
    logging.info(f"Successfully merged {len(results)} condition sets.")
    load_save(results, f"./output/{organization}/policy_{clause_type}_Merge_Logical_Conditions.txt")
    
    return results

# 句子逻辑化（主谓宾条件合并）
def logic_clause_gen(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization) -> List[Dict]:
    '''
    输入：
    rules[
        {
            "Sentence": "do not compromise the privacy of others",
            "Subject": "User",
            "Predicate": "compromise",
            "Object": "the privacy of others",
            "Condition": [],
            "Main_clause_Logic": {
                "Sentence": str,
                "LogicalSubject": str,
                "LogicalObject": str,
                "LogicalPredicate": str,
                "LogicalCondition": str
            }
        }
    ]

    输出：
    [
        {
            "LogicalClause": "完整的逻辑表达式",
            "OriginalClause": "原始句子"
        }
    ]
    '''
    
    results = []
    clauses_to_process = []
    
    # 收集所有需要处理的逻辑子句元素
    for rule in rules:
        if (f'{clause_type}_Logical' in rule and 
            'LogicalSubject' in rule[f'{clause_type}_Logical'] and
            'LogicalPredicate' in rule[f'{clause_type}_Logical'] and
            'LogicalObject' in rule[f'{clause_type}_Logical'] and
            'LogicalCondition' in rule[f'{clause_type}_Logical']):
            
            clauses_to_process.append({
                "Subject": rule[f'{clause_type}_Logical']["LogicalSubject"],
                "Predicate": rule[f'{clause_type}_Logical']["LogicalPredicate"],
                "Object": rule[f'{clause_type}_Logical']["LogicalObject"],
                "Condition": rule[f'{clause_type}_Logical']["LogicalCondition"],
                "OriginalClause": rule["Sentence"] if "Sentence" in rule else ""
            })
    
    # Process logical clause generation in batches
    for i in range(0, len(clauses_to_process), BATCH_SIZE):
        batch_clauses = clauses_to_process[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        
        if not batch_clauses:
            continue
            
        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:

            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")
            
            try:
                clause_str = json.dumps(batch_clauses, ensure_ascii=False)
                clause_logic_prompt = Logic_gen_prompt.replace("{policy}", clause_str).replace("{Elements}", clause_type)
                
                response = llm_client.invoke(clause_logic_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                
                # Core check: Do input and output counts match?
                if len(batch_clauses) == len(batch_results):
                    # Ensure results include the original clause information
                    for j, result in enumerate(batch_results):
                        if isinstance(result, dict) and "OriginalClause" not in result:
                            result["OriginalClause"] = batch_clauses[j].get("OriginalClause", "")
                    
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, generated {len(batch_results)} logical clauses.")
                    batch_processed_successfully = True  # Mark as successful to exit the while loop
                else:
                    logging.warning(
                        f"Mismatched count in batch {batch_num}. "
                        f"Input: {len(batch_clauses)}, Output: {len(batch_results)}. "
                        f"Retrying..."
                    )
                    retry_count += 1

            except Exception as e:
                logging.error(
                    f"Exception on attempt {retry_count + 1} for batch {batch_num}: {str(e)}. "
                    f"Retrying..."
                )
                retry_count += 1
        
        # Log a final error if all retries fail for a batch
        if not batch_processed_successfully:
            logging.error(f"Batch {batch_num} failed after {max_retries} attempts and was skipped.")
    
    logging.info(f"Successfully generated {len(results)} logical clauses.")
    load_save(results, f"./output/{organization}/policy_Logical_{clause_type}.txt")
    
    return results

# 拆分例句
def split_example_sentence(llm_client: LLMClient, rules: List[Dict], clause_type: str, organization) -> List[Dict]:
    '''
    输入：
    rules[
        {
            "ID": 1,
            "Original_Policy": str,
            "Main_Clause": str,
            "Example_Sentences": [str1, str2, ...],  # 或 "Example_Sentence": str
            "Examples": {},
            ...
        }
    ]

    输出：
    更新后的rules列表，其中Example_Sentence/Example_Sentences字段已被拆分处理
    '''
    
    # 收集所有需要处理的示例句子
    examples_to_process = []
    indices_to_update = []  # 记录需要更新的规则索引
    
    for i, rule in enumerate(rules):
        if clause_type in rule:
            examples_to_process.append({
                "original_index": i,
                "example_sentences": rule[clause_type]
            })
            indices_to_update.append(i)
    
    # 分批处理示例句子
    processed_results = []
    for i in range(0, len(examples_to_process), BATCH_SIZE):
        batch_examples = examples_to_process[i:i+BATCH_SIZE]
        
        if not batch_examples:  # 如果当前批次没有示例则跳过
            continue
            
        example_str = json.dumps([x["example_sentences"] for x in batch_examples], ensure_ascii=False)
        split_prompt = Split_Example_Sentence_prompt.replace("{policy}", example_str)
        
        try:
            response = llm_client.invoke(split_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
            batch_results = parse_json_response(response)
            
            # 确保结果数量与输入一致
            if len(batch_results) != len(batch_examples):
                raise ValueError(f"Batch result count mismatch: expected {len(batch_examples)}, got {len(batch_results)}")
            
            processed_results.extend(zip(
                [x["original_index"] for x in batch_examples],
                batch_results
            ))
            logging.info(f"Processed batch {i//BATCH_SIZE + 1}, split {len(batch_examples)} example sets")
        except Exception as e:
            logging.error(f"Error processing batch {i//BATCH_SIZE + 1}: {str(e)}")
            continue
    
    # 更新原始rules
    for original_index, result in processed_results:
        if original_index < len(rules):
            rules[original_index][clause_type] = result["Example_Sentence"]
        else:
            logging.warning(f"Index {original_index} out of bounds for rules list")
    
    logging.info(f"Successfully split {len(processed_results)} example sets")
    load_save(processed_results, f"./output/{organization}/policy_Split_Example_Sentence.txt")
    
    return rules

def logic_save(current_time, response, file_path):

    # 格式化 JSON 字符串，保持缩进
    formatted_json = "```json\n" + json.dumps(response, indent=4, ensure_ascii=False) + "\n```"

    with open(file_path, "a", encoding="utf-8") as f:
        f.write("\n" + "="*50 + "\n")
        f.write(f"时间: {current_time}\n\n")
        f.write("【CHECK前的输出结果】\n")
        f.write(f"模型响应:\n{formatted_json}\n")
        f.write("-"*50 + "\n")

# 所有主句或者例句的逻辑化
def gen_clause_logic_batch(llm_client: LLMClient, rules: List[str], clause_type, organization):

    # 1. 提取句子的主、谓、宾、条件(条件不用分为前提、目的和后果之类的), 谓语要是真正的谓语, 即policy真正应该禁止的事情
    original_length = len(rules)
    
    # 1. 提取句子的主、谓、宾、条件
    logging.info(f"Extracting elements for {clause_type}")
    temp_rules =Extract_elements(llm_client, rules, clause_type, organization)
    for i in range(original_length):
        rules[i][f"{clause_type}_Elements"] = temp_rules[i]

    # """
    # 2. 条件串联拆分
    logging.info(f"Splitting conditions in sequence for {clause_type}")
    temp_condition = Split_condition_in_sequence(llm_client, rules, clause_type, organization)
    for i in range(original_length):
        rules[i][f"{clause_type}_Elements"]["Condition"] = temp_condition[i]["Condition"]

    # 3. 条件并列句拆分
    logging.info(f"Splitting conditional clauses for {clause_type}")
    temp_condition = Split_conditional_clauses(llm_client, rules, clause_type, organization)
    for i in range(original_length):
        rules[i][f"{clause_type}_Elements"]["Condition"] = (
            {} if temp_condition[i] == {} 
            else temp_condition[i]["Condition"]
        )

    # 4. 句子主语逻辑化
    logging.info(f"Logical subject for {clause_type}")
    temp_Subject = logic_Subject(llm_client, rules, clause_type, organization)
    for i in range(original_length):
        rules[i][f"{clause_type}_Logical"] = {}
        rules[i][f"{clause_type}_Logical"]["LogicalSubject"] = temp_Subject[i]["LogicalSubject"]

    # 5. 句子宾语逻辑化
    logging.info(f"Logical object for {clause_type}")
    temp_Object = logic_Object(llm_client, rules, clause_type, organization)
    for i in range(original_length):
        rules[i][f"{clause_type}_Logical"]["LogicalObject"] = temp_Object[i]["LogicalObject"]

    # 6. 句子谓语逻辑化
    logging.info(f"Logical predicate for {clause_type}")
    temp_Predicate = logic_Predicate(llm_client, rules, clause_type, organization)
    for i in range(original_length):
        rules[i][f"{clause_type}_Logical"]["LogicalPredicate"] = temp_Predicate[i]["LogicalPredicate"]

    # 7. 条件逻辑化
    logging.info(f"Logical condition for {clause_type}")
    temp_Condition = logic_Condition(llm_client, rules, clause_type, organization)
    for i in range(original_length):
        rules[i][f"{clause_type}_Logical"]["LogicalCondition"] = temp_Condition[i]

    # 8. 合并条件逻辑化
    logging.info(f"Merging logical conditions for {clause_type}")
    temp_Condition = logic_Condition_merge(llm_client, rules, clause_type, organization)
    for i in range(original_length):
        rules[i][f"{clause_type}_Logical"]["LogicalCondition"] = temp_Condition[i]["LogicalCondition"]

    # 9. 句子逻辑化
    logging.info(f"Generating logical for {clause_type}")
    temp_Clause = logic_clause_gen(llm_client, rules, clause_type, organization)
    for i in range(original_length):
        rules[i][f"{clause_type}_Logical"][f"Logical_{clause_type}"] = temp_Clause[i][f"Logical_{clause_type}"]
    # """
    return rules

# 示例逻辑化
def Logic_Example(llm_client: LLMClient, rules: List[Dict]) -> List[Dict]:
    '''
    示例逻辑化处理函数（分批处理版本）
    
    参数:
        llm_client: LLM客户端实例
        rules: 规则列表，每个规则应包含"Examples"字段
        
    返回:
        处理后的示例逻辑化结果列表
    '''
    
    # 收集所有需要处理的示例
    examples_to_process = []
    for rule in rules:
        if "Examples" in rule:  # 确保Examples存在且非空
            examples_to_process.append(rule["Examples"])
    
    results = []
    
    # 分批处理示例
    for i in range(0, len(examples_to_process), BATCH_SIZE):
        batch_examples = examples_to_process[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        
        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:
            
            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")
            
            try:
                # 准备prompt输入
                example_str = json.dumps(batch_examples, ensure_ascii=False)
                prompt = Logic_Example_gen_prompt.replace("{policy}", example_str)
                
                # 调用LLM处理
                response = llm_client.invoke(prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                
                # Core check: Do input and output counts match?
                if len(batch_examples) == len(batch_results):
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, generated {len(batch_results)} logical examples.")
                    batch_processed_successfully = True  # Mark as successful to exit the while loop
                else:
                    logging.warning(
                        f"Mismatched count in batch {batch_num}. "
                        f"Input: {len(batch_examples)}, Output: {len(batch_results)}. "
                        f"Retrying..."
                    )
                    retry_count += 1

            except Exception as e:
                logging.error(
                    f"Exception on attempt {retry_count + 1} for batch {batch_num}: {str(e)}. "
                    f"Retrying..."
                )
                retry_count += 1
        
        # Log a final error if all retries fail for a batch
        if not batch_processed_successfully:
            logging.error(f"Batch {batch_num} failed after {max_retries} attempts and was skipped.")
    
    logging.info(f"Successfully processed {len(results)} examples")

    return results

def policy_logic(policy_path: str, organization, save_path):

    model_name_do_not = "gpt-4o-mini"
    model_name_Separate = "gpt-4o"

    # '''
    # 读取policy文件
    regulation_text = load_regulation_text(policy_path)
    checknum = 5

    # 1. 为policy根据语义添加do not
    llm_client_do_not = get_llm_client(model_name_do_not)
    regulation_text = Add_do_not(llm_client=llm_client_do_not, rules=regulation_text, organization=organization)

    # 2. 分离每个policy: 主句、例句、示例（例句不用添加到示例中）
    llm_client_separate = get_llm_client(model_name_Separate)
    rules = Separate_main_examples(llm_client=llm_client_separate, regulation_text=regulation_text, organization=organization)

    # 3. 主句逻辑化
    llm_client = get_llm_client("gpt-4o")
    rules = gen_clause_logic_batch(llm_client, rules, MAIN_CLAUSE, organization)


    # 4. 例句拆分
    # regulation_text = load_regulation_text(POLICY_LOGIC_SAVE_PATH)
    # rules = parse_json_response(regulation_text)
    #"""
    rules = split_example_sentence(llm_client, rules, EXAMPLE_CLAUSE, organization)

    # 5. 例句逻辑化(一条policy可能有多个例句，所以要一条一条进行跑)
    # regulation_text = load_regulation_text(POLICY_LOGIC_SAVE_PATH)
    # rules = parse_json_response(regulation_text)
    for i in range(0, len(rules)):

        temp_policy = []
        for j in range(0, len(rules[i][EXAMPLE_CLAUSE])):
            temp = {}
            temp[EXAMPLE_CLAUSE] = rules[i][EXAMPLE_CLAUSE][j]
            temp_policy.append(temp)

        rule = gen_clause_logic_batch(llm_client, temp_policy, EXAMPLE_CLAUSE, organization)
        rules[i]["Example_Sentences_Elements"] = []
        rules[i]["Example_Sentences_Logical"] = []
        for z in range(0, len(rule)):
            rules[i]["Example_Sentences_Elements"].append(rule[z]["Example_Sentences_Elements"])
            rules[i]["Example_Sentences_Logical"].append(rule[z]["Example_Sentences_Logical"])
    
    # print("rules: ", rules)
    load_save(rules, f"./output/{organization}/policy_logic_save_1.txt") 
    # '''
    # 示例逻辑化
    # regulation_text = load_regulation_text(f"./output/{ORGANIZATION}/policy_logic_save_1.txt")
    # rules = parse_json_response(regulation_text)
    original_length = len(rules)
    logging.info(f"Generating logical example")
    logic_example = Logic_Example(llm_client, rules)
    for i in range(0, len(rules)):
        rules[i]["Logical_Example"] = logic_example[i]["Logical_Example"]

    rules = ID_fix(rules)

    load_save(rules, save_path.format(organization)) 
    #"""
    return rules

def policy_gen_from_logic(logic_rule: List[Dict]):

    llm_client = get_llm_client("gpt-4o")
    input_logic = {}
    input_logic["Logical_Main_Clause"] = logic_rule["Main_clause_Logic"]["Logical_Main_Clause"]
    logic_example_sentence = []
    for i in range(0, len(logic_rule["Example_Sentence_Logic"])):
        # print(logic_rule["Example_Sentence_Logic"][i][f"LogicalExample_Sentences_{i}"])

        logic_example_sentence.append(logic_rule["Example_Sentence_Logic"][i][f"Logical_Example_Sentences"])

    input_logic["Logical_Example_Sentence"] = logic_example_sentence

    input_logic["Logical_Examples"] = logic_rule["Example_Logic"]

    Input_str = json.dumps(input_logic, ensure_ascii=False)

    temp_prompt = RECONSTRUCT_POLICY_PROMPT.replace("{policy}", Input_str)

    response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
    print(response)
    policy = parse_json_response_one(response)
    # print(example_sentences)

    return policy["policy"]

def semantic_similarity(sent1: str, sent2: str, tokenizer: AutoTokenizer, model: AutoModel) -> float:
    """
    计算两个句子的语义相似度（余弦相似度）
    
    model = SentenceTransformer(model_name)
    emb1 = model.encode([sent1])
    emb2 = model.encode([sent2])
    sim = cosine_similarity(emb1, emb2)[0][0]
    """

    inputs1 = tokenizer(sent1, return_tensors="pt", truncation=True, padding=True)
    inputs2 = tokenizer(sent2, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        emb1 = model(**inputs1).last_hidden_state.mean(dim=1)
        emb2 = model(**inputs2).last_hidden_state.mean(dim=1)
    sim = cosine_similarity(emb1.numpy(), emb2.numpy())[0][0]
    return sim

def check_semantic_similarity(rules: List[Dict]):
    
    model_name = "/home/xavier/LLM/all-mpnet-base-v2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    sims = []
    for i in range(0, len(rules)):

        test_policy = {}

        policy_from_logic = policy_gen_from_logic(rules[i])
        test_policy["policy_from_logic"] = policy_from_logic

        Original_Policy = rules[i]["Original_Policy"]
        test_policy["Original_Policy"] = Original_Policy

        sim = float(semantic_similarity(policy_from_logic, Original_Policy, tokenizer, model))

        rules[i]["sim"] = sim
        test_policy["sim"] = sim
        sims.append(test_policy)

    load_save(sims, "./sims_1.txt")
    return rules

if __name__ == "__main__":
    setup_logging(task_name="policy_extractor")

    # 创建输出目录（如果不存在）
    output_dir = os.path.join(os.path.dirname(__file__), "../logic/output")
    os.makedirs(output_dir, exist_ok=True)

    # 根据模型名称创建输出文件
    # gemini-2.5-pro-preview-05-06
    
    # rules = policy_logic("./test.txt")

    """
    regulation_text = load_regulation_text("./policy_logic.txt")
    rules = parse_json_response(regulation_text)
    rules = ID_fix(rules)
    """

    # load_save(rules, POLICY_LOGIC_SAVE_PATH) 

    # regulation_text = load_regulation_text(POLICY_LOGIC_SAVE_PATH)
    # rules = parse_json_response(regulation_text)

    # check_semantic_similarity(rules)

    # 测试add do not
    # regulation_text = load_regulation_text("./test.txt")
    # rules = parse_json_response(regulation_text)

    # Add_do_not(llm_client=get_llm_client("gpt-4o-mini"), rules=regulation_text)

    # 测试 Separate_main_examples（分离主句例句和示例）
    # regulation_text = load_regulation_text(policy_add_do_not_path)
    # rules = parse_json_response(regulation_text)
    # Separate_main_examples(get_llm_client("gpt-4o"), rules)

    # 测试Extract_elements（提取主谓宾和条件）
    # regulation_text = load_regulation_text(policy_Main_Sentence_element_path)
    # regulation_text = load_regulation_text("./output/claude/Main_Example_test.txt")
    # rules = parse_json_response(regulation_text)

    # 测试条件并联拆分
    # regulation_text = load_regulation_text(policy_Main_Sentence_element_path)
    # rules = parse_json_response(regulation_text)
    # Split_conditional_clauses(get_llm_client("gpt-4o"), rules, "Main_Clause")

    # 测试条件串联拆分：
    # regulation_text = load_regulation_text(policy_Main_Sentence_condition_split_path)
    # rules = parse_json_response(regulation_text)
    # Split_condition_in_sequence(get_llm_client("gpt-4o"), rules, "Main_Clause")

    # 测试条件逻辑化：
    '''
    regulation_text = load_regulation_text(policy_Main_Sentence_condition_split_in_sequence_path)
    rules = parse_json_response(regulation_text)
    logic_Condition(get_llm_client("gpt-4o"), rules, clause_type="Main_Clause", organization="OpenAI")
    '''

    # 测试合并条件逻辑化：
    '''
    regulation_text = load_regulation_text(policy_Main_Sentence_Condition_logic_path)
    rules = parse_json_response(regulation_text)
    logic_Condition_merge(get_llm_client("gpt-4o"), rules, clause_type="Main_Clause")
    '''

    # 测试句子逻辑化：
    '''
    regulation_text = load_regulation_text(policy_Main_Sentence_Condition_logic_path)
    rules = parse_json_response(regulation_text)
    logic_clause_gen(get_llm_client("gpt-4o"), rules, clause_type="Main_Clause")
    '''

    # 整体测试
    # policy_logic(f"./policy/{ORGANIZATION}.txt")
