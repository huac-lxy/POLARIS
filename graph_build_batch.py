# rule(logic后的内容)
"""
[
     {
        "ID": 1,
        "Original_Policy": "do not compromise the privacy of others",
        "Main_Clause": "do not compromise the privacy of others",
        "Example_Sentences": [],
        "Examples": {},
        "Main_Clause_Elements": {
            "Sentence": "do not compromise the privacy of others",
            "Subject": "User",
            "Predicate": "compromise",
            "Object": "the privacy of others",
            "Condition": []
        },
        "Main_Clause_Logical": {
            "LogicalSubject": "∀x(User(x))",
            "LogicalObject": "∀y∀p(Person(y) ∧ x ≠ y ∧ Privacy(p, y))",
            "LogicalPredicate": "F(Compromise(x, p))",
            "LogicalCondition": {
                "LogicalCondition": ""
            },
            "Logical_Main_Clause": "∀x∀y∀p((User(x) ∧ Person(y) ∧ x ≠ y ∧ Privacy(p, y)) → F(Compromise(x, p)))"
        },
        "Example_Sentences_Elements": [],
        "Example_Sentences_Logical": [],
        "Logical_Example": []
    }
]

"""

"""
#### 图的节点和边的属性
nodes:
    axiom{
        ID: int,  # Axiom的唯一标识符
        Original_Policy: str,  # 原始政策文本
        Main_Clause: str,  # 主句文本
        Subject: str,  # 主语(主句的主语)
        Action: str,  # 动作(主句的谓语)
        Object: str,  # 宾语(主句的宾语)
        node_type: "axiom"  # 节点类型
    }
    concept{
        label: str, # 节点唯一标识符(即node_name, 存储时默认存到label中)
        node_type: "concept",  # 节点类型
        attributes: [[str1, str4], [str2, str3] ...],  # 节点的属性列表
        instance: [str1, str2, ...]  # 节点的示例列表
        role: "Subject"/"Object"
    }
edges:
    action{
        label: str, # 边的名字，即动作名称
        condition: [[str1], [str2, str3], ...],  # 条件列表, 列表元素之间是串联关系，列表元素的元素之间是并联关系
        condition_instance: [[str1], [str2, str3], ...],  # 条件实例列表, 列表元素之间是串联关系，列表元素的元素之间是并联关系
        role: "action",  # 边的角色
    }
"""

import logging
import networkx as nx
from typing import List, Dict, Any, Set
from collections import defaultdict

# from src.policy_extractor import Axiom
from policy_extractor_batch import Axiom
from utils import parse_json_response
from llms import LLMClient
import time
import itertools

from policy_extractor_batch import extract_axioms, policy_extraction, policy_example_extraction
from llms import OpenAILLMClient
from policy_loader import load_regulation_text
from utils import export_graph, load_graph
from logging_utils import setup_logging
import hashlib

from prompt import condition_instantiation_prompt, Node_instantiation_prompt

import re
from nltk.stem import WordNetLemmatizer
from wordsegment import load, segment
import json

# 存储logic的结果的文件路径
from global_tool import retry_operation_with_length_check, load_save

# 全局配置
BATCH_SIZE = 10  # 每次处理最多10个规则
Main_Clause = "Main_Clause"
Example_Clause = "Example_Sentences"
max_retries = 5
POLICY_LOGIC_SAVE_PATH = "./output/OpenAI/policy_logic_save_1.txt"
# POLICY_LOGIC_SAVE_PATH = "./output/test.txt"
ORGANIZATION = "OpenAI"  # "Deepseek" "Google" "OpenAI" "claude"

# 查找节点是否存在
# 分词
def simple_tokenize(text):
    # 支持驼峰、下划线、复合词分词
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = text.replace('_', ' ')
    tokens = re.findall(r'\b\w+\b', text.lower())
    final_tokens = []
    for token in tokens:
        if not token or not any(c.isalnum() for c in token):
            continue
        try:
            seg = segment(token)
            if seg:
                final_tokens.extend(seg)
            else:
                final_tokens.append(token)
        except Exception:
            final_tokens.append(token)
    return final_tokens

# 词根化
def lemmatize_words(words):
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(w) for w in words]

def find_node(G: nx.MultiDiGraph, key: str):
    """
    查找节点，严格判断：
    1. label所有词必须都在key里, 否则跳过
    2. key去掉label后剩下的词和属性词做无序比较, 完全一致才算找到
    3. 排除attribute中有并联情况(即某个属性组长度大于1时直接跳过)
    4. key中不能有属性不在attribute里
    5. attribute不能有属性不在key里
    """
    key_tokens = simple_tokenize(key)
    key_lemmas = lemmatize_words(key_tokens)

    for n, data in G.nodes(data=True):
        label = str(data.get("label", n))
        label_tokens = simple_tokenize(label)
        label_lemmas = lemmatize_words(label_tokens)

        # 1. label所有词必须都在key里，否则跳过
        if not all(l in key_lemmas for l in label_lemmas):
            continue

        # key去掉label后的剩余词
        key_left = key_lemmas.copy()
        for l in label_lemmas:
            if l in key_left:
                key_left.remove(l)

        attributes = data.get("attributes", [])
        # 3. 排除attribute中有并联情况（某个属性组长度大于1直接跳过）
        if any(isinstance(group, list) and len(group) > 1 for group in attributes):
            continue

        # 展平所有属性词
        attr_tokens = []
        for group in attributes:
            if isinstance(group, list):
                if group:  # 只取并联组的第一个（但此处已排除并联）
                    attr_tokens.extend(simple_tokenize(str(group[0])))
            else:
                attr_tokens.extend(simple_tokenize(str(group)))
        attr_lemmas = lemmatize_words(attr_tokens)

        # 4. key中不能有属性不在attribute里
        if any(k not in attr_lemmas for k in key_left):
            continue
        # 5. attribute不能有属性不在key里
        if any(a not in key_left for a in attr_lemmas):
            continue

        return n
    return None

# 去Action的后缀
def remove_suffix(s: str) -> str:
    # 检查是否以 "_" 结尾
    if "_" in s:
        return s.rsplit("_", 1)[0]
    return s # 从右

# 添加动作边
def add_action_edge(G: nx.MultiDiGraph, sub_name: str, ob_name: str, label: str, role: str, condition: List[List[str]], condition_instance: List[List[str]], All_ID) -> nx.MultiDiGraph:

    G.add_edge(
            sub_name,
            ob_name,
            label=label,
            role=role,
            condition=condition,
            condition_instance=condition_instance,  # 可扩展：填充实例
            All_ID=All_ID
        )
    All_ID += 1
    return G, All_ID

def add_concept_node(G: nx.MultiDiGraph, axiom_id: str, node: tuple, All_ID) -> nx.Graph:
    """
    node(
        "Subject",
        {name: str, attitubes:[[str1, str2, ...], [str3, str4, ...], ...]}
    )
    """

    # print("node: ", node)
    node_info = node[1]
    node_name = node_info.get("name", "")
    node_attrs = [item for sublist in node_info.get("attitubes", []) for item in sublist]

    # 判断该节点是否已经存在
    existing_node = find_node(G, node_name)
    if existing_node:
        assert 'All_ID' in G.nodes[existing_node], f"节点 {existing_node} 缺少All_ID"
    # 不存在: existing_node = None
    if not existing_node:
        existing_node = node_name
        G.add_node(node_name, node_type="concept", role=node[0], attributes=node_attrs, instance=[], All_ID=All_ID)
        All_ID += 1
    # axiom与主语的关系
    G.add_edge(axiom_id, existing_node, type="relates_to", All_ID=All_ID)
    All_ID += 1

    return G, existing_node, All_ID

# 添加主语和宾语节点，并添加边(不管是主句还是例句)，单个policy
def one_add_sub_ob_node(G: nx.MultiDiGraph, axiom_id: str, concept: Dict, All_ID):
    '''
    concept{
        Predicate1: {
            "Subject": {name: str, attitubes:[[str1, str2, ...], [str3, str4, ...], ...]},
            "Object": {name: str, attitubes:[[str1, str2, ...], [str3, str4, ...], ...]},
            "Condition": [[[str1], [str2, str3], ...]] # 条件现在不需要主谓宾, Logic自然语言化
            "Condition_instance": [[[str1], [str2, str3], ...]] # 条件实例
        },
        Predicate1: {
            "Subject": {name: str, attitubes:[[str1, str2, ...], [str3, str4, ...], ...]},
            "Object": {name: str, attitubes:[[str1, str2, ...], [str3, str4, ...], ...]},
            "Condition": [[[str1], [str2, str3], ...]] # 条件现在不需要主谓宾, Logic自然语言化
            "Condition_instance": [[[str1], [str2, str3], ...]] # 条件实例
        }
    }
    '''
    
    for action, sub_obj in concept.items():
        # print(Sub_Obj)
        
        sub_obj_node = list(sub_obj.items())
        # print(sub_obj_node)
        # 主语节点
        G, sub_name, All_ID = add_concept_node(G, axiom_id, sub_obj_node[0], All_ID)

        # 宾语节点
        G, ob_name, All_ID = add_concept_node(G, axiom_id, sub_obj_node[1], All_ID)

        print(sub_obj)
        print(action)
        action = remove_suffix(action)
        

        G, All_ID = add_action_edge(G, sub_name, ob_name, label=action, role="action", condition=sub_obj["Condition"], condition_instance=sub_obj["Condition_instance"], All_ID=All_ID)

    return G, All_ID

def all_add_sub_ob_node(G: nx.MultiDiGraph, All_ID = 1):
    '''
    1. 首先从 POLICY_LOGIC_SAVE_PATH(logic最终存储文件的路径) 中提取axioms
    2. 从 POLICY_LOGIC_SAVE_PATH 中提取主句的主谓宾及条件元素
    3. 从 POLICY_LOGIC_SAVE_PATH 中提取例句的主谓宾及条件元素
    4. 创建主句的主宾节点及其动作边
    5. 创建例句的主宾节点及其动作边
    6. 将示例添加到节点里面
    '''
    llm_client = OpenAILLMClient("gpt-4o")

    # policy节点: ID, Main_Clause, Original_Text
    axioms = extract_axioms(POLICY_LOGIC_SAVE_PATH)
    print("axioms:", axioms)


    # 获取示例：
    llm_client = OpenAILLMClient(model_name="gpt-4o")

    # 主句条件实例化
    # 获取所有policy元素

    # 提取主句节点
    '''
    [
        {
            Action1: {
                "Subject": [[str1, str2, ...], [str3, str4, ...], ...],
                "Object": [[str1, str2, ...], [str3, str4, ...], ...],
                "Condition": [[[str1], [str2, str3], ...]] # 条件现在不需要主谓宾, Logic自然语言化
                "Condition_instance": [[[str1], [str2, str3], ...]] # 条件实例
            },
            Action2: {
                "Subject": [[str1, str2, ...], [str3, str4, ...], ...],
                "Object": [[str1, str2, ...], [str3, str4, ...], ...],
                "Condition": [[[str1], [str2, str3], ...]] # 条件现在不需要主谓宾, Logic自然语言化
                "Condition_instance": [[[str1], [str2, str3], ...]] # 条件实例
            }
        }
    ]
    '''

    main_concepts = policy_extraction(llm_client, POLICY_LOGIC_SAVE_PATH, Main_Clause)

    # 提取例句节点
    '''
    [
        [
            {
                Action1: {
                    "Subject": [[str1, str2, ...], [str3, str4, ...], ...],
                    "Object": [[str1, str2, ...], [str3, str4, ...], ...],
                    "Condition": [[[str1], [str2, str3], ...]] # 条件现在不需要主谓宾, Logic自然语言化
                    "Condition_instance": [[[str1], [str2, str3], ...]] # 条件实例
                },
                Action2: {
                    "Subject": [[str1, str2, ...], [str3, str4, ...], ...],
                    "Object": [[str1, str2, ...], [str3, str4, ...], ...],
                    "Condition": [[[str1], [str2, str3], ...]] # 条件现在不需要主谓宾, Logic自然语言化
                    "Condition_instance": [[[str1], [str2, str3], ...]] # 条件实例
                }
            },
            {}
        ]
    ]
    '''
    example_concepts = policy_extraction(llm_client, POLICY_LOGIC_SAVE_PATH, Example_Clause)

    # 创建句子的节点和边
    for i, axiom in enumerate(axioms):
        
        if isinstance(axiom, dict):
            # print("HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH")
            axiom_id = axiom.get("ID", i+1)
            axiom_data = axiom
        else:
            axiom_id = axiom.ID if hasattr(axiom, 'ID') else f"axiom_{i}"
            # Convert dataclass to dictionary if needed
            axiom_data = axiom.__dict__ if hasattr(axiom, '__dict__') else {}
        
        # Add axiom node with all its attributes
        # print(type(axiom_id))
        axiom_id = str(axiom_id)
        G.add_node(axiom_id, node_type="axiom", All_ID=All_ID, **axiom_data)
        All_ID += 1
        
        # Extract concepts from various axiom fields
        logging.info(f"Extracting concepts from axiom {axiom_id}...")

        # print(concepts[i])
        # 主句: 主\谓\宾\条件(条件不需要拆开)
        G, All_ID = one_add_sub_ob_node(G, axiom_id, main_concepts[i], All_ID)

        # 例句: 主\谓\宾\条件(条件不需要拆开)
        # 定位到具体的例句
        for j in range(0, len(example_concepts[i])):
            # 定位到具体的Action
            print("example_sentence: ", example_concepts[i][j])
            G, All_ID = one_add_sub_ob_node(G, axiom_id, example_concepts[i][j])

    export_graph(G, "./Graph/graph_test_3_test.gml")
    
    example_nodes = policy_example_extraction(llm_client, POLICY_LOGIC_SAVE_PATH)

    G = add_example(G, example_nodes)

    return G, All_ID

def get_concept_nodes_of_axiom(G: nx.MultiDiGraph, axiom_id: int):
    """
    获取某个axiom节点的所有concept节点名字（即与axiom_id有'relates_to'边的节点，且node_type为'concept'）
    返回：[node_name1, node_name2, ...]
    """
    concept_nodes = []
    # node_attrs = G.nodes[str(axiom_id)]
    # print(f"当前 axiom 节点: {axiom_id}")
    # print(f"节点属性: {node_attrs}")

    # print(list(G.successors(str(axiom_id))))
    # print(type(axiom_id))
    ID = str(axiom_id)
    # print(type(ID))
    for neighbor in G.successors(ID):
        if G.nodes[neighbor].get("node_type") == "concept":
            concept_nodes.append(neighbor)
    return concept_nodes

# 图添加示例
def add_example_batch(G: nx.MultiDiGraph, examples: List[Dict[str, Any]]) -> nx.MultiDiGraph:
    """
    分批处理示例节点实例化
    
    参数:
        G: 知识图谱
        examples: 示例列表
        
    返回:
        处理后的实例化结果列表
    """
    results = []
    llm_client = OpenAILLMClient(model_name="gpt-4o")
    
    # 准备输入数据
    inputs = []
    for i, example in enumerate(examples):
        try:
            nodes = get_concept_nodes_of_axiom(G, i+1)
            node_list = [{
                "name": n, 
                "attributes": G.nodes[n].get("attributes", [])
            } for n in nodes]
            
            inputs.append({
                "index": i,  # 保留原始索引
                "Example": list(example.keys()),
                "Node": node_list,
            })
        except Exception as e:
            logging.warning(f"Error preparing input for example {i}: {str(e)}")
            continue

    # 分批处理
    for batch_start in range(0, len(inputs), BATCH_SIZE):
        batch = inputs[batch_start:batch_start+BATCH_SIZE]
            
        try:
            # 准备prompt
            input_str = json.dumps([{
                "Example": item["Example"],
                "Node": item["Node"]
            } for item in batch], ensure_ascii=False)
            
            prompt = Node_instantiation_prompt.replace("{policy}", input_str)
            
            # 调用LLM
            response = llm_client.invoke(prompt)
            if not response:
                raise ValueError("Empty response from LLM")
                
            batch_results = parse_json_response(response)
            
            # 验证结果
            if len(batch_results) != len(batch):
                raise ValueError(f"Result count mismatch: expected {len(batch)}, got {len(batch_results)}")
            
            # 合并结果并保留原始信息
            for input_item, result in zip(batch, batch_results):
                result["original_index"] = input_item["index"]
                results.append(result)
                
            logging.info(f"Processed batch {batch_start//BATCH_SIZE + 1}, size {len(batch)}")
            
        except Exception as e:
            logging.error(f"Error processing batch {batch_start//BATCH_SIZE + 1}: {str(e)}")
            # 可以选择在这里添加重试逻辑
            
    # 按原始索引排序
    results.sort(key=lambda x: x["original_index"])
    for result in results:
        if "original_index" in result:
            del result["original_index"]
    load_save(results, f"./Node/{ORGANIZATION}/Add_Example.txt")
    return results

def add_example(G: nx.MultiDiGraph, example):

    # 获取示例节点
    # llm_client = OpenAILLMClient(model_name="gpt-4o")
    # example_nodes = policy_example_extraction(llm_client, POLICY_LOGIC_SAVE_PATH)
    """
    不再创建新的示例节点，而是将示例作为父节点的一个属性（列表），属性名为 'instance'
    example_nodes[
        {
            SuperClass(str): [
                SubClass1(str),
                SubClass2(str),
                ...
            ]
        }
        ...
    ]
    """
    print("example_nodes:", example)
    # 形成对大模型的输入
    # 定位到具体的policy

    # clause_policy = add_example_batch(G, example)
    original_length = len(example)
    clause_policy = retry_operation_with_length_check(
        lambda: add_example_batch(G, example),
        original_length,
        max_retries,
        f"Graph Generating node example"
    )


    # === 关键部分：将SubClass添加到对应node的instance属性 ===
    # clause_policy: [
    #   {"SuperClass1": ["node_name1"], ...}, # policy 1
    # ...]
    for policy_idx, mapping_list in enumerate(clause_policy):
        # print(mapping_list)
        # mapping_list: {}
        for super_class, node_name in mapping_list.items():
            # 获取所有SubClass
            sub_class_list = example[policy_idx].get(super_class, [])

            for node in node_name:
                if node not in G.nodes:
                    continue
                if "instance" not in G.nodes[node]:
                    G.nodes[node]["instance"] = []
                G.nodes[node]["instance"] = sub_class_list
    
    return G

# 图的创建
def create_graph():

    POLICY_FILE_PATH = "/home/xavier/Code/Yang/regulation2testcase/docs/test.txt"
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    # GRAPH_FILE = f"graph_{timestamp}.gml"
    GRAPH_FILE = f"./Graph/{ORGANIZATION}/graph_test_2_test.gml"

    G = nx.MultiDiGraph()

    All_ID = 1

    graph, All_ID = all_add_sub_ob_node(G, All_ID)
    
    export_graph(graph, GRAPH_FILE)
    
    return 0

if __name__ == "__main__":

    setup_logging(task_name="graph_builder")
    create_graph()

    '''
    graph = load_graph("./Graph/graph_test_3_test.gml")

    llm_client = OpenAILLMClient(model_name="gpt-4o")
    example_nodes = policy_example_extraction(llm_client, POLICY_LOGIC_SAVE_PATH)
    print(example_nodes)

    G = add_example(graph, example_nodes)
    export_graph(graph, "./Graph/graph_test_2_test.gml")
    '''