import os
import json
import logging
import networkx as nx
from typing import List, Dict, Any, Optional
import re
from nltk.stem import WordNetLemmatizer
from wordsegment import load, segment
from policy_extractor_batch import extract_axioms, policy_extraction, policy_example_extraction

import logging
import networkx as nx
from typing import List, Dict, Any, Set

from utils import parse_json_response
from utils import export_graph, load_graph
from logging_utils import setup_logging
import hashlib

from prompt import Node_instantiation_prompt

from llms import OpenAILLMClient
from global_tool import load_save, retry_operation_with_length_check, get_llm_client

BATCH_SIZE = 10  # 每次处理最多10个规则


class GraphBuilder:
    def __init__(self, graph_path: Optional[str] = None, output_path="./Graph/merged_graph.gml", organization=None, policy_files=None):
        """
        初始化图构建器
        
        Args:
            graph_path: 现有图文件的路径（如果为None则创建新图）
        """
        self.graph_path = graph_path
        self.output_path = output_path
        self.organization = organization
        self.policy_files = policy_files
        self.G = self._initialize_graph()
        self.All_ID = self._get_max_all_id()  # 从图中现有的最大All_ID开始
        self.processed_files = set()
        self.max_retries = 5
        self.axiom_num = 1
        # 加载已处理的文件记录（如果存在）
        self._load_processed_files()
    
    def _initialize_graph(self) -> nx.MultiDiGraph:
        """初始化或加载现有图"""
        if self.graph_path and os.path.exists(self.graph_path):
            logging.info(f"Loading existing graph from {self.graph_path}")
            return load_graph(self.graph_path)
        else:
            logging.info("Creating new graph")
            return nx.MultiDiGraph()
    
    def _get_max_all_id(self) -> int:
        """获取图中现有的最大All_ID"""
        max_id = 0
        for _, node_data in self.G.nodes(data=True):
            if 'All_ID' in node_data:
                max_id = max(max_id, node_data['All_ID'])
        for _, _, edge_data in self.G.edges(data=True):
            if 'All_ID' in edge_data:
                max_id = max(max_id, edge_data['All_ID'])
        return max_id + 1  # 从下一个可用ID开始
    
    def simple_tokenize(self, text):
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
    def lemmatize_words(self, words):
        lemmatizer = WordNetLemmatizer()
        return [lemmatizer.lemmatize(w) for w in words]

    def find_node(self, key: str):
        """
        查找节点，严格判断：
        1. label所有词必须都在key里, 否则跳过
        2. key去掉label后剩下的词和属性词做无序比较, 完全一致才算找到
        3. 排除attribute中有并联情况(即某个属性组长度大于1时直接跳过)
        4. key中不能有属性不在attribute里
        5. attribute不能有属性不在key里
        """
        key_tokens = self.simple_tokenize(key)
        key_lemmas = self.lemmatize_words(key_tokens)

        for n, data in self.G.nodes(data=True):
            label = str(data.get("label", n))
            label_tokens = self.simple_tokenize(label)
            label_lemmas = self.lemmatize_words(label_tokens)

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
                        attr_tokens.extend(self.simple_tokenize(str(group[0])))
                else:
                    attr_tokens.extend(self.simple_tokenize(str(group)))
            attr_lemmas = self.lemmatize_words(attr_tokens)

            # 4. key中不能有属性不在attribute里
            if any(k not in attr_lemmas for k in key_left):
                continue
            # 5. attribute不能有属性不在key里
            if any(a not in key_left for a in attr_lemmas):
                continue

            return n
        return None

    # 去Action的后缀
    def remove_suffix(self, s: str) -> str:
        # 检查是否以 "_" 结尾
        if "_" in s:
            return s.rsplit("_", 1)[0]
        return s # 从右

    # 添加动作边
    def add_action_edge(self, sub_name: str, ob_name: str, label: str, role: str, condition: List[List[str]], condition_instance: List[List[str]]) -> nx.MultiDiGraph:

        self.G.add_edge(
                sub_name,
                ob_name,
                label=label,
                role=role,
                condition=condition,
                condition_instance=condition_instance,  # 可扩展：填充实例
                All_ID=self.All_ID
            )
        self.All_ID += 1

    def add_concept_node(self, axiom_id: str, node: tuple) -> nx.Graph:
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
        existing_node = self.find_node(node_name)
        if existing_node:
            assert 'All_ID' in self.G.nodes[existing_node], f"节点 {existing_node} 缺少All_ID"
        # 不存在: existing_node = None
        if not existing_node:
            existing_node = node_name
            self.G.add_node(node_name, node_type="concept", role=node[0], attributes=node_attrs, instance=[], All_ID=self.All_ID)
            self.All_ID += 1
        # axiom与主语的关系
        self.G.add_edge(axiom_id, existing_node, type="relates_to", All_ID=self.All_ID)
        self.All_ID += 1

        return existing_node

    # 添加主语和宾语节点，并添加边(不管是主句还是例句)，单个policy
    def one_add_sub_ob_node(self, axiom_id: str, concept: Dict):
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
            sub_name = self.add_concept_node(axiom_id, sub_obj_node[0])

            # 宾语节点
            ob_name = self.add_concept_node(axiom_id, sub_obj_node[1])

            print(sub_obj)
            print(action)
            action = self.remove_suffix(action)
            
            self.add_action_edge(sub_name, ob_name, label=action, role="action", condition=sub_obj["Condition"], condition_instance=sub_obj["Condition_instance"])

    def get_concept_nodes_of_axiom(self, axiom_id: int):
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
        for neighbor in self.G.successors(ID):
            if self.G.nodes[neighbor].get("node_type") == "concept":
                concept_nodes.append(neighbor)
        return concept_nodes

    # 图添加示例
    def add_example_batch(self, examples: List[Dict[str, Any]], organization) -> nx.MultiDiGraph:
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
                nodes = self.get_concept_nodes_of_axiom(i+1)
                node_list = [{
                    "name": n, 
                    "attributes": self.G.nodes[n].get("attributes", [])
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
            batch = inputs[batch_start:batch_start + BATCH_SIZE]
            batch_num = batch_start // BATCH_SIZE + 1

            # --- Added: Retry Logic ---
            retry_count = 0
            batch_processed_successfully = False
            while retry_count < self.max_retries and not batch_processed_successfully:
                
                if retry_count > 0:
                    logging.info(f"Retrying batch {batch_num} (Attempt {retry_count + 1}/{self.max_retries})...")
                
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
                    
                    # Core check: Do input and output counts match?
                    if len(batch_results) == len(batch):
                        # 合并结果并保留原始信息
                        for input_item, result in zip(batch, batch_results):
                            result["original_index"] = input_item["index"]
                            results.append(result)
                        
                        logging.info(f"Successfully processed batch {batch_num}, size {len(batch)}")
                        batch_processed_successfully = True  # Mark as successful to exit the while loop
                    else:
                        logging.warning(
                            f"Mismatched count in batch {batch_num}. "
                            f"Input: {len(batch)}, Output: {len(batch_results)}. "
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
                logging.error(f"Batch {batch_num} failed after {self.max_retries} attempts and was skipped.")
                
        # 按原始索引排序并清理
        results.sort(key=lambda x: x["original_index"])
        for result in results:
            if "original_index" in result:
                del result["original_index"]
                
        load_save(results, f"./Node/{organization}/Add_Example.txt")
        return results

    # ##################################################################
    # ############# THIS IS THE MODIFIED FUNCTION ######################
    # ##################################################################
    def add_example(self, example_data, organization):
        """
        将示例作为新节点添加到图中，并用 role="instance" 的边连接到其父概念节点。

        Args:
            example_data: 从 policy_example_extraction 返回的原始示例列表。
            organization: 当前处理的组织名称。
        """
        logging.info("Starting to add example nodes and instance edges to the graph.")

        # `example_data` is the original list of examples, used to get sub-class lists.
        # It looks like: [{"SuperClass1": [SubClass1, SubClass2]}, ...]

        # `clause_policy` is the result from the LLM mapping SuperClass strings to concept node names.
        # It looks like: [{"SuperClass1": ["concept_node_name_A"]}, ...]
        
        clause_policy = self.add_example_batch(example_data, organization)

        # `clause_policy` format: [{"SuperClass_Name": ["parent_node_name_1", "parent_node_name_2"]}, ...]
        for policy_idx, mapping_dict in enumerate(clause_policy):
            for super_class, parent_node_name_list in mapping_dict.items():
                
                # Retrieve the list of actual example strings (sub-classes)
                # example_data[policy_idx] is the dict for the current policy, e.g., {"SuperClass1": [SubClass1, SubClass2]}
                sub_class_list = example_data[policy_idx].get(super_class, [])

                # Iterate through each parent concept node the LLM identified for this SuperClass
                for parent_node_name in parent_node_name_list:
                    if parent_node_name not in self.G.nodes:
                        logging.warning(f"Parent concept node '{parent_node_name}' not found in graph. Skipping linking for this node.")
                        continue

                    # Iterate through each example instance string
                    for instance_text in sub_class_list:
                        if not isinstance(instance_text, str) or not instance_text.strip():
                            continue
                        
                        # 1. Add the example as a new node if it doesn't already exist.
                        # Using the example text itself as the node identifier.
                        if instance_text not in self.G.nodes:
                            self.G.add_node(
                                instance_text,
                                label=instance_text,
                                node_type="instance",  # Mark this node as an instance/example
                                All_ID=self.All_ID
                            )
                            self.All_ID += 1
                            logging.debug(f"Added instance node: '{instance_text}'")
                        
                        # 2. Add a directed edge from the new instance node to its parent concept node.
                        self.G.add_edge(
                            instance_text,      # Source node (the example)
                            parent_node_name,   # Target node (the concept)
                            role="instance",    # The specified role for the edge
                            All_ID=self.All_ID
                        )
                        self.All_ID += 1
                        logging.debug(f"Added instance edge: '{instance_text}' -> '{parent_node_name}'")
        
        logging.info("Finished adding example nodes and instance edges.")


    def _load_processed_files(self):
        """加载已处理的文件记录"""
        processed_file = "./processed_files.txt"
        if os.path.exists(processed_file):
            with open(processed_file, 'r') as f:
                self.processed_files = set(line.strip() for line in f if line.strip())
    
    def _save_processed_files(self):
        """保存已处理的文件记录"""
        processed_file = "./processed_files.txt"
        with open(processed_file, 'w') as f:
            for file_path in self.processed_files:
                f.write(f"{file_path}\n")
    
    def all_add_sub_ob_node(self, policy_logic_save_path: str, Main_Clause: str, Example_Clause: str, organization) -> nx.MultiDiGraph:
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
        axioms = extract_axioms(policy_logic_save_path)
        # print("axioms:", axioms)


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

        main_concepts = policy_extraction(llm_client, policy_logic_save_path, Main_Clause, organization)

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
        example_concepts = policy_extraction(llm_client, policy_logic_save_path, Example_Clause, organization)

        # 创建句子的节点和边
        for i, axiom in enumerate(axioms):
            
            if isinstance(axiom, dict):
                # print("HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH")
                axiom_id = axiom.get("ID", self.axiom_num)
                axiom_data = axiom
            else:
                axiom_id = axiom.ID if hasattr(axiom, 'ID') else f"axiom_{self.axiom_num}"
                # Convert dataclass to dictionary if needed
                axiom_data = axiom.__dict__ if hasattr(axiom, '__dict__') else {}
            # Add axiom node with all its attributes
            # print(type(axiom_id))
            axiom_id = str(self.axiom_num)
            self.axiom_num += 1
            self.G.add_node(axiom_id, node_type="axiom", All_ID=self.All_ID, **axiom_data)
            self.All_ID += 1
            
            # Extract concepts from various axiom fields
            logging.info(f"Extracting concepts from axiom {axiom_id}...")

            # print(concepts[i])
            # 主句: 主\谓\宾\条件(条件不需要拆开)
            self.one_add_sub_ob_node(axiom_id, main_concepts[i])

            # 例句: 主\谓\宾\条件(条件不需要拆开)
            # 定位到具体的例句
            for j in range(0, len(example_concepts[i])):
                # 定位到具体的Action
                print("example_sentence: ", example_concepts[i][j])
                self.one_add_sub_ob_node(axiom_id, example_concepts[i][j])

        export_graph(self.G, f"./Graph/{organization}/graph_test_3_test.gml")
        
        example_nodes = policy_example_extraction(llm_client, policy_logic_save_path, organization)

        self.add_example(example_nodes, organization)

    def process_single_policy_file(self, policy_file: str, organization) -> bool:
        """处理单个policy文件"""
        try:

            self.all_add_sub_ob_node(policy_file, "Main_Clause", "Example_Sentences", organization)
            
            return True
            
        except Exception as e:
            logging.error(f"Error processing {policy_file}: {e}")
            return False
    
    def save_graph(self, output_path: str):
        """保存图到文件"""
        export_graph(self.G, output_path)
        logging.info(f"Graph saved to {output_path}")

    def process_policy_files(self):
        """处理指定的policy文件列表"""
        if not self.policy_files:
            logging.info("No policy files to process")
            return
        
        # 过滤掉已处理的文件
        new_files = [f for f in self.policy_files if f not in self.processed_files]
        if not new_files:
            logging.info("All specified files have already been processed")
            return
        
        logging.info(f"Found {len(new_files)} new policy files to process")
        
        # 处理每个文件
        
        success_count = 0
        for policy_file in new_files:
            print(self.organization[success_count])
            print(len([n for n in self.G.nodes() if self.G.nodes[n].get('node_type') == 'axiom']))
            print(len(self.G.nodes()))
            self.process_single_policy_file(policy_file, self.organization[success_count])
            success_count += 1
        
        # 保存图
        self.save_graph(self.output_path)
        
        # 保存处理记录
        self._save_processed_files()
        
        logging.info(f"Processed {success_count}/{len(new_files)} files successfully")

def main():
    # 配置
    OUTPUT_GRAPH = "./Graph/test/merged_graph.gml"
    EXISTING_GRAPH = None  # 如果已有图，指定路径；否则为None创建新图
    
    organization = ["OpenAI"]
    
    # 手动指定要处理的policy文件列表
    POLICY_FILES = [
        "./token_num/1/logic/OpenAI/policy_logic_save_1.txt",
        #"./output/claude/policy_logic_save_1.txt"
    ]
    
    # 设置日志
    setup_logging(task_name="graph_builder")
    
    # 初始化图构建器
    builder = GraphBuilder(EXISTING_GRAPH, OUTPUT_GRAPH, organization, POLICY_FILES)
    
    # 处理指定的policy文件
    builder.process_policy_files()
    
    # 输出统计信息
    logging.info(f"Final graph statistics:")
    logging.info(f"  Nodes: {builder.G.number_of_nodes()}")
    logging.info(f"  Edges: {builder.G.number_of_edges()}")
    logging.info(f"  Axiom nodes: {len([n for n in builder.G.nodes() if builder.G.nodes[n].get('node_type') == 'axiom'])}")
    logging.info(f"  Concept nodes: {len([n for n in builder.G.nodes() if builder.G.nodes[n].get('node_type') == 'concept'])}")
    # ############# THIS IS THE ADDED LINE ######################
    logging.info(f"  Instance nodes: {len([n for n in builder.G.nodes() if builder.G.nodes[n].get('node_type') == 'instance'])}")
    logging.info(f"  Max All_ID: {builder.All_ID}")


if __name__ == "__main__":
    main()