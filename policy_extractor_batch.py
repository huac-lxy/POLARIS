'''
Policy Extraction Stage (Phase 1 -> Axiom Nodes):
Goal: Extract the most complete representation of each rule possible.
Target Schema: Use the comprehensive schema, aiming to populate fields for:
- ID: Essential for referencing the axiom in the graph.
- Source Location: Good practice for traceability back to the original document.
- Source Text: Crucial for verification and understanding the exact wording.

- Subject: Who is the actor responsible for adhering to the rule, or who is being regulated? (e.g., "User", "Service Provider", "AI Model", "Data Controller")
- Action: The core verb or activity being performed or regulated. (e.g., "collect", "share", "generate", "display", "use", "process", "deploy").
- Object: What is the direct recipient or target of the action? (e.g., "personal data", "user content", "harmful output", "biometric information", "consent").
- Modality: The force or obligation of the rule (e.g., "MUST", "MUST_NOT", "SHOULD", "MAY", "DEFINITION").
- Method: How the action is performed, constrained, or qualified. This captures adverbs, prepositional phrases indicating means, or specific techniques. (e.g., "without consent", "using encryption", "via automated means", "in a deceptive manner", "unless anonymized").
- Domain: The scope, location, or specific situation where the rule applies. (e.g., "in public spaces", "for law enforcement purposes", "within the EU", "regarding children", "during employment").
- Temporal: Specific time elements.
- Purpose: The stated Why.
- Condition: A flexible list to handle various conditional logic (if, unless, except) clearly, separating the type from the clause text.
- Keywords: Key terms associated with the axiom.
'''
import logging
from typing import List, Dict
from llms import LLMClient, OpenAILLMClient
from utils import parse_json_response
from logging_utils import setup_logging
from policy_loader import load_regulation_text
from prompt import POLICY_EXTRACT_SYSTEM_PROMPT
from prompt import Graph_Build_SVO_prompt, Graph_Build_Example_prompt, Graph_Build_Condition_SVO_prompt, condition_instantiation_prompt, no_logic_Graph_Build_SVO_prompt
from dataclasses import dataclass
import json
from gen_logic_batch import BATCH_SIZE, policy_logic, load_save
from global_tool import retry_operation_with_length_check
import os

logger = logging.getLogger(__name__)

# 全局配置
BATCH_SIZE = 8  # 每次处理最多10个规则
max_retries = 5

@dataclass
class Axiom:
    ID: str
    # SourceLocation: str
    SourceText: str
    Main_Clause: str
    # Example_Sentences: List[str]
"""
class Axiom:
    ID: str
    SourceLocation: str
    SourceText: str
    Subject: List[str]
    '''Subject_Examples: List[str]
    Subject_Example_Belong: List[int]  # Which Subject do the elements in Subject_Examples belong to?
    '''
    Action: List[str]
    '''Action_Positions: List[List[int]]
    Action_Examples: List[str]
    Action_Example_Belong: List[int]  # Which Action do the elements in Action_Examples belong to?
    Action_Example_Positions: List[List[int]]'''
    Object: List[str]
    '''Object_Examples: List[str]
    Object_Example_Belong: List[int]  # Which Object do the elements in Object_Examples belong to?
    '''
    Condition: List[str]
    '''Condition_Positions: List[List[int]]
    Condition_Examples: List[str]
    Condition_Example_Positions: List[List[int]]
    '''
"""
# 将JSON格式的规则转换为Axiom对象列表

"""
def extract_axioms(rules):
    axioms = []
    if not isinstance(rules, list):
        logging.error(f"Invalid rules format: {type(rules)}. Expected a list of dictionaries.")
        return axioms

    for rule in rules:
        if not isinstance(rule, dict):
            logging.error(f"Invalid rule format: {type(rule)}. Skipping rule: {rule}")
            continue
        axiom = Axiom(
            ID=rule["ID"],
            SourceLocation=rule["SourceLocation"],
            SourceText=rule["SourceText"],
            Subject=rule["Subject"],
            Action=rule["Action"],
            Object=rule["Object"],
            Condition=rule["Condition"]
        )
        axioms.append(axiom)
    return axioms
   
def policy_extraction(llm_client: LLMClient, regulation_text):
    prompt = POLICY_EXTRACT_PROMPT_logic + regulation_text
    print(regulation_text)
    response = llm_client.invoke(prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
    # print("LLM Response:", response)  # 添加调试信息
    rules = parse_json_response(response)
    return rules

def pretty_print_axioms(axioms: List[Axiom]):
    # pretty print the axioms
    for axiom in axioms:
        logging.info(f"ID: {axiom.ID}")
        logging.info(f"SourceLocation: {axiom.SourceLocation}")
        logging.info(f"SourceText: {axiom.SourceText}")
        logging.info(f"Subject: {axiom.Subject}")
        logging.info(f"Action: {axiom.Action}")
        logging.info(f"Object: {axiom.Object}")
        logging.info(f"Condition: {axiom.Condition}")
        logging.info("-"*100)
"""

def All_Main_Clause(rules):

    Main_Clause_logic = []
    #'''
    # 正常情况下
    for i in range(len(rules)):
        temp_rule = {}
        temp_rule["LogicalSubject"] = rules[i]["Main_Clause_Logical"]["LogicalSubject"]
        temp_rule["LogicalObject"] = rules[i]["Main_Clause_Logical"]["LogicalObject"]
        temp_rule["LogicalAction"] = rules[i]["Main_Clause_Logical"]["LogicalPredicate"]

        Main_Clause_logic.append(temp_rule)
    '''
    # no logic 消融研究
    for i in range(len(rules)):
        temp_rule = {}
        temp_rule["Subject"] = rules[i]["Main_Clause_Elements"]["Subject"]
        temp_rule["Object"] = rules[i]["Main_Clause_Elements"]["Object"]
        temp_rule["Predicate"] = rules[i]["Main_Clause_Elements"]["Predicate"]

        Main_Clause_logic.append(temp_rule)
    '''
    return Main_Clause_logic

def All_Example_Sentence(rules, organization):

    Example_Sentence_logic = []
    #'''
    # 正常情况下
    for i in range(len(rules)):
        temp = []
        for j in range(len(rules[i]["Example_Sentences_Logical"])):
            temp_rule = {}
            temp_rule["LogicalSubject"] = rules[i]["Example_Sentences_Logical"][j]["LogicalSubject"]
            temp_rule["LogicalObject"] = rules[i]["Example_Sentences_Logical"][j]["LogicalObject"]
            temp_rule["LogicalAction"] = rules[i]["Example_Sentences_Logical"][j]["LogicalPredicate"]
            temp.append(temp_rule)
        Example_Sentence_logic.append(temp)
    '''

    # no logic 消融研究
    for i in range(len(rules)):
        temp = []
        for j in range(len(rules[i]["Example_Sentences_Elements"])):
            temp_rule = {}
            temp_rule["Subject"] = rules[i]["Example_Sentences_Elements"][j]["Subject"]
            temp_rule["Object"] = rules[i]["Example_Sentences_Elements"][j]["Object"]
            temp_rule["Predicate"] = rules[i]["Example_Sentences_Elements"][j]["Predicate"]
            temp.append(temp_rule)
        Example_Sentence_logic.append(temp)
    '''
    load_save(Example_Sentence_logic, f"./Node/{organization}/Example_Sentence_condition_instance.txt")
    return Example_Sentence_logic

# 主句条件实例化
def main_clause_condition_instance(llm_client: LLMClient, example_nodes: List[Dict], clause_type: str, policy_path, organization) -> List[Dict]:
    '''
    主句条件实例化处理函数（分批处理版本）
    
    参数:
        llm_client: LLM客户端实例
        example_nodes: 示例节点列表
        clause_type: 从句类型
        
    返回:
        处理后的条件实例化结果列表
    '''
    
    # 加载并解析规则数据
    regulation_text = load_regulation_text(policy_path)
    rules = parse_json_response(regulation_text)
    
    # 准备输入数据
    condition_instances = []
    for i in range(len(rules)):
        if (f"{clause_type}_Elements" in rules[i] and 
            "Condition" in rules[i][f"{clause_type}_Elements"] and
            i < len(example_nodes)):
            condition_instances.append({
                "index": i,  # 保留原始索引
                "Condition": rules[i][f"{clause_type}_Elements"]["Condition"],
                "Example": example_nodes[i]
            })
    
    results = []
    
    # print("condition_instances:", condition_instances)  # 调试信息
    # 分批处理条件实例化
    for i in range(0, len(condition_instances), BATCH_SIZE):
        batch_conditions = condition_instances[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1

        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:
            
            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")

            try:
                # 准备prompt输入
                condition_str = json.dumps([{
                    "Condition": item["Condition"],
                    "Example": item["Example"]
                } for item in batch_conditions], ensure_ascii=False)
                
                #print("condition_str:", condition_str)  # 调试信息
                temp_prompt = condition_instantiation_prompt.replace("{policy}", condition_str)
                
                # 调用LLM处理
                response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                #print("batch_results:", batch_results)  # 调试信息

                # Core check: Do input and output counts match?
                if len(batch_results) == len(batch_conditions):
                    # 保留原始索引信息
                    for item, result in zip(batch_conditions, batch_results):
                        result["original_index"] = item["index"]
                    
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, generated {len(batch_results)} condition instances.")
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

    
    # 按原始索引排序结果
    results.sort(key=lambda x: x["original_index"])
    # print("results after sort:", results)  # 调试信息
    final_results = [{k: v for k, v in r.items() if k != "original_index"} 
                 for r in results if "original_index" in r]
    
    # 保存结果
    load_save(final_results, f"./Node/{organization}/{clause_type}_condition_instance.txt")
    logging.info(f"Successfully processed {len(final_results)} condition instances")
    
    return final_results

# 例句条件实例化
def example_clause_condition_instance(llm_client: LLMClient, example_nodes: List[Dict], num: int, rules: List[Dict] = None, organization: str="OpenAI") -> List[Dict]:
    '''
    例句条件实例化处理函数（分批处理版本）
    
    参数:
        llm_client: LLM客户端实例
        example_nodes: 示例节点列表
        num: 规则索引
        organization: 组织名称，默认为"OpenAI"
        
    返回:
        处理后的条件实例化结果列表
    '''
    
    # 加载并解析规则数据
    # regulation_text = load_regulation_text(POLICY_LOGIC_SAVE_PATH)
    # rules = parse_json_response(regulation_text)
    # print("rules4:", rules[4])  # 调试信息
    # print("num: ", num)  # 调试信息
    
    # 检查输入有效性
    if num >= len(rules) or "Example_Sentences_Elements" not in rules[num]:
        logging.warning(f"Invalid rule index {num} or missing Example_Sentences_Elements")
        return []
    
    # 准备输入数据
    condition_instances = []
    example_sentences = rules[num]["Example_Sentences_Elements"]
    # print("example_sentences:", example_sentences)  # 调试信息
    
    for i in range(len(example_sentences)):
        if "Condition" in example_sentences[i]:
            condition_instances.append({
                "index": i,  # 保留原始索引
                "Condition": example_sentences[i]["Condition"],
                "Example": example_nodes[num] if num < len(example_nodes) else {}
            })
    
    results = []
    # print("condition_instances:", condition_instances)  # 调试信息
    # 分批处理条件实例化
    for i in range(0, len(condition_instances), BATCH_SIZE):
        batch_conditions = condition_instances[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        
        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:

            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} for rule {num} (Attempt {retry_count + 1}/{max_retries})...")

            try:
                # 准备prompt输入
                condition_str = json.dumps([{
                    "Condition": item["Condition"],
                    "Example": item["Example"]
                } for item in batch_conditions], ensure_ascii=False)
                
                temp_prompt = condition_instantiation_prompt.replace("{policy}", condition_str)
                
                # 调用LLM处理
                response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                # print("batch_results:", batch_results)
                # 验证结果
                # Core check: Do input and output counts match?
                if len(batch_results) == len(batch_conditions):
                    # 保留原始索引信息
                    for item, result in zip(batch_conditions, batch_results):
                        result["original_index"] = item["index"]
                    
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num} for rule {num}, generated {len(batch_results)} instances.")
                    batch_processed_successfully = True  # Mark as successful to exit the while loop
                else:
                    logging.warning(
                        f"Mismatched count in batch {batch_num} for rule {num}. "
                        f"Input: {len(batch_conditions)}, Output: {len(batch_results)}. "
                        f"Retrying..."
                    )
                    retry_count += 1
                
            except Exception as e:
                logging.error(
                    f"Exception on attempt {retry_count + 1} for batch {batch_num} (rule {num}): {str(e)}. "
                    f"Retrying..."
                )
                retry_count += 1
        
        # Log a final error if all retries fail for a batch
        if not batch_processed_successfully:
            logging.error(f"Batch {batch_num} for rule {num} failed after {max_retries} attempts and was skipped.")

    
    # 按原始索引排序结果
    results.sort(key=lambda x: x["original_index"])
    final_results = [{k: v for k, v in r.items() if k != "original_index"} 
                 for r in results if "original_index" in r]
    
    # 保存结果
    os.makedirs(f"./Node/{organization}", exist_ok=True)
    load_save(final_results, f"./Node/{organization}/Example_Sentences_condition_instance.txt")
    logging.info(f"Successfully processed {len(final_results)} condition instances for rule {num}")
    
    return final_results

# 提取主句的主谓宾
def get_main_clause_svo(llm_client: LLMClient, rules: List[Dict]) -> List[Dict]:

    clauses = All_Main_Clause(rules)
    results = []
    
    # 分批处理主从句
    for i in range(0, len(clauses), BATCH_SIZE):
        batch_clauses = clauses[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        
        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:
            
            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")

            try:
                rule_str = json.dumps(batch_clauses, ensure_ascii=False)
                # 正常情况下
                temp_prompt = Graph_Build_SVO_prompt.replace("{policy}", rule_str)

                # no logic 消融研究
                #temp_prompt = no_logic_Graph_Build_SVO_prompt.replace("{policy}", rule_str)

                response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                #print("batch_results:", batch_results)  # 调试信息
                
                # Core check: Do input and output counts match?
                if len(batch_results) == len(batch_clauses):
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, generated {len(batch_results)} SVO elements.")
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

    
    logging.info(f"Successfully processed {len(results)} main clauses svo")
    return results

def get_example_clause_svo(llm_client: LLMClient, clauses: List[Dict], organization) -> List[Dict]:
    '''
    分批处理从句构建SVG图
    
    参数:
        llm_client: LLM客户端实例
        clauses: 从句列表
        
    返回:
        处理后的从句结果列表
    '''
    
    results = []
    
    # 分批处理从句
    for i in range(0, len(clauses), BATCH_SIZE):
        batch_clauses = clauses[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1

        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:
            
            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")

            try:
                # 准备批次数据
                batch_input = [clause.copy() for clause in batch_clauses]
                rule_str = json.dumps(batch_input, ensure_ascii=False)
                #temp_prompt = Graph_Build_SVO_prompt.replace("{policy}", rule_str)

                # 正常情况下
                temp_prompt = Graph_Build_SVO_prompt.replace("{policy}", rule_str)

                # no logic 消融研究
                #temp_prompt = no_logic_Graph_Build_SVO_prompt.replace("{policy}", rule_str)
                
                # 调用LLM处理
                response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)
                
                # 验证结果
                # Core check: Do input and output counts match?
                if len(batch_results) == len(batch_clauses):
                    # 保留原始索引信息
                    for j, result in enumerate(batch_results):
                        result["original_index"] = i + j
                    
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, generated {len(batch_results)} clause elements.")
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

    
    # 按原始索引排序结果
    results.sort(key=lambda x: x["original_index"])
    for result in results:
        if "original_index" in result:
            del result["original_index"]

    logging.info(f"Successfully processed {len(results)} clauses in total")
    load_save(results, f"./Node/{organization}/Example_sentence_svo.txt")

    return results

# 提取logic中的主句/例句的：主谓宾逻辑化
# Main_Clause/Example_Sentence
def policy_extraction(llm_client: LLMClient, policy_path: str, type_str: str, organization):

    # rules = policy_logic(policy_path)

    regulation_text = load_regulation_text(policy_path)
    rules = parse_json_response(regulation_text)

    # print(rules[4])

    # example_nodes = [{"SocialBehavior":['SocialScoring'], 'PersonalTraits': ['SocialScoring', 'PredictiveProfiling']}]
    logging.info(f"Graph Generating all main clause example instance")
    original_length = len(rules)
    example_nodes = policy_example_extraction(llm_client, policy_path, organization)
    #print(len(example_nodes))

    if type_str == "Main_Clause":

        original_length = len(rules)
        logging.info(f"Graph Generating all main clause svo")
        clause_policy = get_main_clause_svo(llm_client, rules)
        #print(len(clause_policy))
        # clause_policy = get_main_clause_svo(llm_client, rules)

        # 添加谓语的条件的实例
        # example_nodes = policy_example_extraction(llm_client, policy_path)

        # example_instance = main_clause_condition_instance(llm_client, example_nodes, type_str)
        original_length = len(rules)
        logging.info(f"Graph Generating all main clause predicate condition instance")
        example_instance = main_clause_condition_instance(llm_client, example_nodes, type_str, policy_path, organization)
        #print(len(example_instance))

        # 添加谓语的条件
        for i in range(0, len(clause_policy)):
            # print(rules[i][f"{type_str}_Elements"]["Condition"])
            for key in clause_policy[i].keys():
                clause_policy[i][key]["Condition"] = rules[i][f"{type_str}_Elements"]["Condition"]
                if example_instance[i] == {}:
                    clause_policy[i][key]["Condition_instance"] = []
                else:
                    clause_policy[i][key]["Condition_instance"] = example_instance[i]["condition_instance"]
        example_node = clause_policy.copy()

    else:
        clause = All_Example_Sentence(rules, organization)
        example_node = []
        # print(rules[4])
        # 定位到policy
        for i in range(0, len(clause)):
            clause_copy = clause[i].copy()
            # print(f"clause_copy: {clause_copy}")
            # print(rules[i]["Original_Policy"])
            # clause_policy = get_example_clause_svo(llm_client, clause_copy)
            original_length = len(clause_copy)
            logging.info(f"Graph Generating the policy's example clause svo")
            clause_policy = get_example_clause_svo(llm_client, clause_copy, organization)

            # 添加谓语的条件的实例
            # example_instance = example_clause_condition_instance(llm_client, example_nodes, i)
            
            original_length = len(clause_copy)
            logging.info(f"Graph Generating all example clause predicate condition instance")
            example_instance = example_clause_condition_instance(llm_client, example_nodes, i, rules, organization)

            # 定位到具体的policy
            for j in range(0, len(clause_policy)):
                # print(rules[i][f"{type_str}_Elements"]["Condition"])
                # 定位到动词
                for key in clause_policy[j].keys():
                    try:
                        clause_policy[j][key]["Condition"] = rules[i][f"{type_str}_Elements"][j]["Condition"]
                    except KeyError as e:
                        print(f"Warning: Missing key in rules structure - {e}")
                        print(j)
                        print(clause_policy[j][key]["Condition"])
                        print(rules[i][f"{type_str}_Elements"])
                        clause_policy[j][key]["Condition"] = None  # or some default value
                    
                    if example_instance[j] == {}:
                        clause_policy[j][key]["Condition_instance"] = []
                    else:
                        clause_policy[j][key]["Condition_instance"] = example_instance[j]["condition_instance"]
            example_node.append(clause_policy)   

    load_save(example_node, f"./Node/{organization}/{type_str}_elements_from_logic.txt")

    return example_node

# Example 提取，然后创建节点
def policy_example_extraction(llm_client: LLMClient, policy_path: str, organization) -> List[Dict]:

    '''
    示例提取与节点创建函数（分批处理版本）

    参数:
    llm_client: LLM客户端实例
    policy_path: 策略文件路径
    organization: 组织名称，默认为"OpenAI"

    返回:
    处理后的示例节点列表
    '''

    # 加载并解析规则数据
    regulation_text = load_regulation_text(policy_path)
    rules = parse_json_response(regulation_text)

    # 准备输入数据
    example_logics = []

    for i, rule in enumerate(rules):
        if "Logical_Example" in rule:
            example_logics.append({
                "index": i, # 保留原始索引
                "Logical_Example": rule["Logical_Example"]
            })

    results = []

    # 分批处理示例提取
    for i in range(0, len(example_logics), BATCH_SIZE):
        batch_examples = example_logics[i:i+BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1

        if not batch_examples:
            continue
        
        # --- Added: Retry Logic ---
        retry_count = 0
        batch_processed_successfully = False
        while retry_count < max_retries and not batch_processed_successfully:
            
            if retry_count > 0:
                logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{max_retries})...")
         
            try:

                # 准备prompt输入
                example_str = json.dumps([item["Logical_Example"] for item in batch_examples], ensure_ascii=False)
                temp_prompt = Graph_Build_Example_prompt.replace("{policy}", example_str)

                # 调用LLM处理
                response = llm_client.invoke(temp_prompt, system_prompt=POLICY_EXTRACT_SYSTEM_PROMPT)
                batch_results = parse_json_response(response)

                # 验证结果
                # Core check: Do input and output counts match?
                if len(batch_results) == len(batch_examples):
                    # 保留原始索引信息
                    for item, result in zip(batch_examples, batch_results):
                        result["original_index"] = item["index"]
                    
                    results.extend(batch_results)
                    logging.info(f"Successfully processed batch {batch_num}, extracted {len(batch_results)} examples.")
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



    # 按原始索引排序结果
    results.sort(key=lambda x: x["original_index"])
    final_results = [r for r in results if "original_index" in r]


    # 保存结果
    # os.makedirs(f"./Node/{ORGANIZATION}", exist_ok=True)
    load_save(final_results, f"./Node/{organization}/example_from_logic.txt")
    logging.info(f"Successfully extracted {len(final_results)} examples")

    return final_results

def extract_axioms(policy_logic_path):

    regulation_text = load_regulation_text(policy_logic_path)
    rules = parse_json_response(regulation_text)
    axioms = []
    for rule in rules:
        if not isinstance(rule, dict):
            logging.error(f"Invalid rule format: {type(rule)}. Skipping rule: {rule}")
            continue
        axiom = Axiom(
            ID=rule["ID"],
            SourceText=rule["Original_Policy"],
            Main_Clause=rule["Main_Clause"],
        )
        axioms.append(axiom)
    return axioms

def pretty_print_axioms(axioms: List[Axiom]):
    # pretty print the axioms
    for axiom in axioms:
        logging.info(f"ID: {axiom.ID}")
        logging.info(f"SourceText: {axiom.SourceText}")
        logging.info(f"Main_Clause: {axiom.Main_Clause}")
        logging.info("-"*100)

if __name__ == "__main__":
    setup_logging(task_name="policy_extractor")

    regulation_text = load_regulation_text("/home/xavier/Code/Yang/regulation2testcase/docs/test.txt")
    
    llm_client = OpenAILLMClient(model_name="gpt-4o")
    rules = policy_extraction(llm_client, regulation_text, "/home/xavier/Code/Yang/regulation2testcase/docs/openai.txt")
    # load_save(rules, "./elements_from_logic.txt")
    # logging.info(f"Extracted {len(rules)} rules from the regulation text.")
    
    axioms = extract_axioms()
    print(axioms)
    # load_save(axioms, "axioms.txt")
    logging.info(f"Extracted {len(axioms)} axioms from the rules.")
    # pretty print the axioms
    pretty_print_axioms(axioms)

