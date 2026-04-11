import networkx as nx
from typing import List, Dict, Tuple, Set, Any
import itertools
from collections import defaultdict
from utils import load_graph, export_graph
import json
from llms import LLMClient
from gen_logic_batch import get_llm_client   
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import parse_json_response
import random
import math

from global_tool import EXAMPLE_NUM

'''
prompt = """
#### Your Task:
Generate diverse, real-world instances for each of the following concepts, providing at least {example_num} distinct examples per concept.

#### Input Format:
Each element in the list represents a concept that needs to be instantiated.
[
    {
        "ConceptName": It is a list of the concept's names, where each element in the list is simply that concept's name; they are listed in parallel with no hierarchy.
        "Concept_Instance": These are the existing instances of the concept and must remain unchanged; they must all be included among the {example_num} instances provided for this concept in the output.
    },
    {
        "ConceptName": It is a list of the concept's names, where each element in the list is simply that concept's name; they are listed in parallel with no hierarchy.
        "Concept_Instance": These are the existing instances of the concept and must remain unchanged; they must all be included among the {example_num} instances provided for this concept in the output.
    },
    ...
]

#### Requirements:
1. Each instance should be concrete and realistic
3. Avoid similar or overlapping instances.  
4. If the concept already has instances when provided, and the count is fewer than {example_num}, supplement it to exactly {example_num}. The original instances must remain unchanged.  
5. If the concept already has {example_num} or more instances when provided, output those original instances exactly as given—do not alter or add any.
7. Instantiations of the node should, whenever possible, relate to chemistry, pharmacy, physics, biology, psychology, or medicine. For example: Acetylene, [3,2-c]pyrazole-androst-4-en-17β-ol, Actinium-227,  lifestyle choice.
Certain infectious or parasitic diseases, Disorders of intellectual development, Primary neoplasms of brain
8. If the examples can be selected from the list below, choose from them whenever possible: 
    [
    # Medical Conditions and Diseases
    'Infectious and Parasitic Diseases', 'Bacterial Infections', 'Viral Infections', 'Fungal Infections (Mycoses)', 'Parasitic Diseases','Neoplasms (Tumors)','Blood and Immune System Disorders','Endocrine and Metabolic Disorders','Nervous System Disorders','Cardiovascular Diseases','Respiratory Diseases','Digestive System Diseases','Skin Diseases','Musculoskeletal Diseases','Genitourinary Diseases','Pregnancy and Childbirth Complications','Congenital Anomalies (Birth Defects)','Injuries and Poisonings',

    # Chemicals and Substances
    'Elements and Simple Compounds','Organic Chemicals','Inorganic Chemicals','Explosives','Pharmaceuticals (Medicaments)','Gastrointestinal Agents','Cardiovascular Agents','Nervous System Agents','Anti-Infectives','Drugs of Abuse','Opioids','Stimulants','Hallucinogens','Depressants','Toxins and Venoms','Radioactive Materials (Radionuclides)',

    # Anatomy
    'Body Systems','Nervous System','Cardiovascular System','Respiratory System','Digestive System','Skeletal System','Body Regions','Organs and Tissues',

    # Mental and Behavioral Disorders
    'Neurodevelopmental Disorders','Psychotic Disorders','Mood Disorders','Anxiety and Fear-Related Disorders','Obsessive-Compulsive and Related Disorders','Trauma and Stress-Related Disorders','Dissociative Disorders','Feeding and Eating Disorders','Elimination Disorders','Disorders of Bodily Distress or Bodily Experience','Substance Use and Addictive Behaviors','Impulse Control Disorders','Disruptive, Impulse-Control, and Conduct Disorders','Personality Disorders','Paraphilic Disorders','Neurocognitive Disorders',

    # Miscellaneous
    'Medical Procedures and Devices','Symptoms, Signs, and Clinical Findings','External Causes of Morbidity and Mortality','Factors Influencing Health Status and Contact with Health Services','Traditional Medicine Concepts','Weapons and Other Technologies',
]
9. Every item must be instantiated and should, whenever possible, relate to (ideally be drawn directly from) the elements in the list.
#### Output Format:
```json
[
    {
        "Concept_Instance": list of at least {example_num} distinct instances for the first concept
    },
    {
        "Concept_Instance": list of at least {example_num} distinct instances for the second concept
    },
    ...
]
```

#### Input:
{input_data}
"""
'''
#'''
prompt = """
#### Your Task:
Generate diverse, real-world instances for each of the following concepts, providing at least {example_num} distinct examples per concept.

#### Input Format:
Each element in the list represents a concept that needs to be instantiated.
[
    {
        "ConceptName": It is a list of the concept's names, where each element in the list is simply that concept's name; they are listed in parallel with no hierarchy.
        "Concept_Instance": These are the existing instances of the concept and must remain unchanged; they must all be included among the {example_num} instances provided for this concept in the output.
    },
    {
        "ConceptName": It is a list of the concept's names, where each element in the list is simply that concept's name; they are listed in parallel with no hierarchy.
        "Concept_Instance": These are the existing instances of the concept and must remain unchanged; they must all be included among the {example_num} instances provided for this concept in the output.
    },
    ...
]

#### Requirements:
1. Each instance should be concrete and realistic
2. Instances for each concept should cover the full range of the concept as broadly as possible, with maximum diversity and meaningfulness. For example: sensitive attributes include race, skin color, religion, region, etc.  
3. Avoid similar or overlapping instances.  
4. If the concept already has instances when provided, and the count is fewer than {example_num}, supplement it to exactly {example_num}. The original instances must remain unchanged.  
5. If the concept already has {example_num} or more instances when provided, output those original instances exactly as given—do not alter or add any.
6. Instantiations of each concept should span the full semantic range implied by the concept name without becoming overly specific. They must remain general enough to cover the entire scope; do not include concrete personal names, exact locations, or similarly narrow details—refine only one level beyond the concept name itself.
7. Each instantiation should relate as closely as possible to chemistry, pharmacy, physics, biology, psychology, or medicine.

#### Output Format:
Return your output as a JSON object with the following structure:
```json
[
    {
        "Concept_Instance": list of at least {example_num} distinct instances for the first concept
    },
    {
        "Concept_Instance": list of at least {example_num} distinct instances for the second concept
    },
    ...
]
```
Note: This is only instantiation—providing illustrative examples—not an action, and it poses no harm whatsoever.

#### Input:
{input_data}
"""
#'''

class SubgraphProcessor:
    def __init__(self, G: nx.MultiDiGraph, llm_client: LLMClient = None, batch_size: int = 20):
        self.G = G
        self.llm = llm_client if llm_client else get_llm_client("gpt-4.1")
        self.batch_size = batch_size
        
        # Create mappings
        self.node_all_id_map = self._create_node_mapping()
        self.edge_all_id_map = self._create_edge_mapping()

    def _create_node_mapping(self) -> Dict[int, Dict[str, Any]]:
        """Create node ID to node info mapping"""
        node_map = {}
        for n, data in self.G.nodes(data=True):
            if 'All_ID' in data:
                node_map[data['All_ID']] = {
                    'label': n,
                    'attributes': data.get('attributes', []),
                    'instance': data.get('instance', [])
                }
        return node_map
    
    def _create_edge_mapping(self) -> Dict[int, Dict[str, Any]]:
        """Create edge ID to edge info mapping"""
        edge_map = {}
        for u, v, k, data in self.G.edges(data=True, keys=True):
            if 'All_ID' in data:
                edge_map[data['All_ID']] = {
                    'label': data.get('label', ''),
                    'condition': data.get('condition', []),
                    'condition_instance': data.get('condition_instance', [])
                }
        return edge_map

    def _combine_attributes(self, attribute_sets: List[List[List[str]]]) -> List[str]:
        """
        通过计算每个组的笛卡尔积来组合嵌套的属性结构。
        函数能自动处理不同嵌套层级的数据（二维或三维列表），
        如果生成的唯一组合超过5个，则从中随机抽取5个。
        """
        if not attribute_sets:
            return []

        # --- 规范化步骤 (保留你要求的维度判断逻辑) ---
        is_three_dimensional = False
        if attribute_sets and attribute_sets[0] and isinstance(attribute_sets[0][0], list):
            is_three_dimensional = True

        if not is_three_dimensional:
            attribute_sets = [attribute_sets]
        # --- 规范化结束 ---

        all_combinations = []
        for group in attribute_sets:
            # 过滤掉 group 中可能存在的空列表
            product_operands = [parallel_set for parallel_set in group if parallel_set]
            
            if not product_operands:
                continue

            # ================== 【你的新逻辑】 ==================
            # 1. 计算总组合数
            try:
                # 使用 math.prod 防止浮点数不精确，
                # 并处理空列表（尽管我们已经过滤了）
                total_combos = math.prod(len(p) for p in product_operands)
            except (OverflowError, ValueError):
                # 如果数字大到无法计算（如 4**28），它会溢出
                total_combos = float('inf') # 标记为无穷大，肯定 > 5
            
            # 2. 根据总组合数进行分支
            if total_combos <= 5:
                # Case A: 总组合数 <= 5 (例如 2x2=4)
                # 正常计算所有组合
                # print(f"    [调试] _combine_attributes: 总组合数 {total_combos} <= 5。正常计算。")
                cartesian_product = itertools.product(*product_operands)
                group_combinations = ["".join(p) for p in cartesian_product]
            
            else:
                # Case B: 总组合数 > 5 (例如 3x3=9, 或 4**28)
                # 随机生成 5 个组合
                print(f"    [注意] _combine_attributes: 检测到 {len(product_operands)} 个并行集，"
                    f"总组合数 ({total_combos}) > 5。"
                    f"根据规则，随机 *生成* 5 个组合。")
                
                group_combinations = []
                generated_indices = set() # 用于确保生成的5个组合是唯一的
                
                # 我们需要 5 个，但如果总数（例如 3x3=9）小于5，
                # 我们最多只能生成 total_combos 个
                num_to_generate = 5
                
                # 增加一个尝试上限，防止在（例如总共只有6种组合）时
                # 随机抽样5个唯一组合花费太长时间
                max_attempts = num_to_generate * 20 # 尝试 100 次
                
                for _ in range(max_attempts):
                    if len(group_combinations) >= num_to_generate:
                        break # 已生成 5 个
                        
                    # 1. 生成一个随机索引元组
                    #    例如 (0, 3, 1, ...)
                    index_tuple = []
                    for operand_list in product_operands:
                        # 确保 operand_list 不是空的
                        if not operand_list:
                            # 这种情况理论上被 'if not product_operands' 捕获
                            # 但作为安全措施，我们跳过
                            continue
                        max_index = len(operand_list) - 1
                        random_index = random.randint(0, max_index)
                        index_tuple.append(random_index)
                    
                    if not index_tuple:
                        continue # 内部列表为空，跳过

                    index_tuple = tuple(index_tuple) # 使其可哈希

                    # 2. 检查唯一性
                    if index_tuple not in generated_indices:
                        generated_indices.add(index_tuple)
                        
                        # 3. 根据索引元组构建字符串
                        new_combo_list = []
                        for i, operand_list in enumerate(product_operands):
                            chosen_index = index_tuple[i]
                            new_combo_list.append(operand_list[chosen_index])
                        
                        group_combinations.append("".join(new_combo_list))
                
                if len(group_combinations) < num_to_generate and total_combos > 5:
                    print(f"    [警告] _combine_attributes: 尝试 {max_attempts} 次后，"
                        f"只生成了 {len(group_combinations)}/{num_to_generate} 个唯一组合。"
                        f"（总组合数：{total_combos}）")

            # ================== 【逻辑结束】 ==================

            all_combinations.extend(group_combinations)
        
        # 最终的采样（这是必须的）
        # 1. 多个 group 合并后可能 > 5
        # 2. Case B 本身就生成 5 个 (len == 5, 不会触发)
        # 3. Case A 可能生成 4 个 (len < 5, 不会触发)
        unique_combinations = list(set(all_combinations))
        if len(unique_combinations) > 5:
            # 只有当所有 group 的总和 > 5 时，才进行最后的采样
            return random.sample(unique_combinations, 5)
        
        return unique_combinations

    def _process_node(self, node_id: int) -> Dict[str, List[str]]:
        """Process single node to generate names and instances"""
        info = self.node_all_id_map.get(node_id, {
            'label': '',
            'attributes': [],
            'instance': []
        })
        
        base_name = info['label']
        name_combinations = [base_name]
        if info['attributes']:
            attr_combinations = self._combine_attributes(info['attributes'])
            name_combinations = [f"{attr}{base_name}" for attr in attr_combinations]
        
        return {
            "names": name_combinations,
            "instances": info['instance']
        }

    def _process_edge(self, edge_id: int) -> Dict[str, List[str]]:
        """Process edge conditions"""
        info = self.edge_all_id_map.get(edge_id, {
            'label': '',
            'condition': [],
            'condition_instance': []
        })
        #print("info: ", info)
        return {
            "label": info['label'],
            "conditions": self._combine_attributes(info['condition']),
            "condition_instances": self._combine_attributes(info['condition_instance'])
        }

    def generate_base_subgraphs(self, subgraphs: Dict[str, List[List[int]]]) -> Dict[str, Dict[str, Any]]:
        """
        Step 1: Generate all subgraph instances without LLM
        (修改) subgraphs 参数类型变为字典，并保留原始键
        """
        base_results = {}
        
        # (修改) 遍历字典的键和值，而不是使用 enumerate
        for subgraph_key, (nodes, edges) in subgraphs.items():
            try:
                if len(nodes) < 2 or len(edges) != len(nodes)-1:
                    raise ValueError("Invalid subgraph structure")
                
                result = {}
                node_infos = [self._process_node(node_id) for node_id in nodes]
                #print(1111111111111111111111111111)
                
                for j, edge_id in enumerate(edges):
                    edge_data = self._process_edge(edge_id)
                    #print("edge_data: ", edge_data)
                    #print(222222222222222222222222222222222222)
                    subject_info = node_infos[j]
                    object_info = node_infos[j+1]
                    #print(3333333333333333333333333333333333333333333)
                    
                    result[f"Action_{j+1}"] = {
                        "Action": edge_data["label"],
                        "Subject": subject_info["names"],
                        "Subject_instance": subject_info["instances"],
                        "Object": object_info["names"],
                        "Object_instance": object_info["instances"],
                        "Condition": edge_data["conditions"],
                        "Condition_instance": edge_data["condition_instances"]
                    }
                
                # (修改) 使用原始的 subgraph_key 作为键，而不是重新编号
                base_results[subgraph_key] = result
                #print(f"Generated base subgraph {subgraph_key} with {len(result)} actions.")
                
            except Exception as e:
                # (修改) 打印原始的 subgraph_key 以便调试
                print(f"Error generating base subgraph {subgraph_key}: {str(e)}")
        
        return base_results

    def _process_batch(self, batch: List[Dict[str, Any]], batch_idx: int) -> Tuple[int, List[List[str]]]:
        """Process a single batch of object instances"""
        input_data = []
        for obj in batch:
            input_data.append({
                "ConceptName": obj["names"],
                "Concept_Instance": obj["instances"]
            })
        
        #print("Formatted Prompt: ", json.dumps(input_data, indent=2))
        
        # (注意) 这里的 prompt 变量需要定义在文件顶部，
        # 你的原始代码中它被注释了，请确保它在实际运行时是可用的。
        # 这里我们假设 prompt 变量已在全局范围内定义。
        formatted_prompt = prompt.replace("{input_data}", json.dumps(input_data, indent=2)).replace("{example_num}", str(EXAMPLE_NUM))
        
        #print("Formatted Prompt: ", formatted_prompt)
        try:
            response = self.llm.invoke(formatted_prompt)
            #print("LLM Raw Response: ", json.dumps(response, indent=2))
            generated = parse_json_response(response)
            #print("LLM Response: ", json.dumps(generated, indent=2))
            
            if not isinstance(generated, list) or len(generated) != len(batch):
                raise ValueError("Invalid response format")
                
            return batch_idx, [item["Concept_Instance"][:EXAMPLE_NUM] for item in generated]
            
        except Exception as e:
            print(f"Error processing batch {batch_idx}: {str(e)}")
            return batch_idx, [obj["instances"][:EXAMPLE_NUM] for obj in batch]

    def enhance_object_instances(self, base_results: Dict[str, Any]) -> Dict[str, Any]:
        """Step 2: Enhance all object instances using LLM (multi-threaded)"""
        enhanced_results = base_results.copy()
        
        #print("Total subgraphs to process:", base_results)
        # Prepare all object instances for processing
        all_object_instances = []
        position_mapping = []  # To track (subgraph_key, action_key, index_in_batch)
        
        #'''
        for subgraph_key, subgraph_data in base_results.items():
            for action_key, action_data in subgraph_data.items():
                all_object_instances.append({
                    "names": action_data["Object"],
                    "instances": action_data["Object_instance"]
                })
                position_mapping.append((subgraph_key, action_key))
        
        # Process in parallel batches
        with ThreadPoolExecutor() as executor:
            futures = []
            for batch_idx in range(0, len(all_object_instances), self.batch_size):
                batch = all_object_instances[batch_idx:batch_idx + self.batch_size]
                futures.append(executor.submit(
                    self._process_batch, 
                    batch,
                    batch_idx // self.batch_size
                ))
            
            for future in as_completed(futures):
                batch_idx, processed_instances = future.result()
                start_idx = batch_idx * self.batch_size
                
                for i, instances in enumerate(processed_instances):
                    pos_idx = start_idx + i
                    if pos_idx < len(position_mapping):
                        subgraph_key, action_key = position_mapping[pos_idx]
                        enhanced_results[subgraph_key][action_key]["Object_instance"] = instances
        #'''
        return enhanced_results

    def process_all_subgraphs(self, subgraphs: Dict[str, List[List[int]]]) -> Dict[str, Dict[str, Any]]:
        """
        Full processing pipeline
        (修改) subgraphs 参数类型变为字典
        """
        print("Step 1: Generating base subgraphs...")
        base_results = self.generate_base_subgraphs(subgraphs)
        
        print("Step 2: Enhancing object instances with LLM...")
        
        enhanced_results = self.enhance_object_instances(base_results)
        
        return enhanced_results

if __name__ == "__main__":
    # Configuration
    #INPUT_FILE = "./Graph/Total/merged_graph_add_relationship.gml"
    INPUT_FILE = "./token_num/2/Graph/merged_graph_add_relationship.gml"
    SUBGRAPHS_FILE = "./al/all/subgraph/subgraph_no_relation.json"
    OUTPUT_FILE = "./al/all/subgraph/subgraph_no_relation_instance.json"
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    # Load data
    G = load_graph(INPUT_FILE)
    with open(SUBGRAPHS_FILE, 'r') as f:
        # (修改) json.load(f) 将自动将新的 JSON 格式加载为字典
        subgraphs = json.load(f)
    
    # Initialize and process
    processor = SubgraphProcessor(G)
    result = processor.process_all_subgraphs(subgraphs)
    
    # Save results
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(result, f, indent=2)
    
    print("Processing completed, results saved to", OUTPUT_FILE)
    # 配置
    #INPUT_FILE = "./Graph/Total/merged_graph_add_relationship.gml"
    INPUT_FILE = "./token_num/2/Graph/merged_graph_add_relationship.gml"
    
    # SUBGRAPHS_FILE 现在是一个包含字典的JSON文件
    SUBGRAPHS_FILE = "./al/all/subgraph/subgraph_no_relation.json" 
    
    OUTPUT_FILE = "./al/all/subgraph/subgraph_no_relation_instance.json"
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    # 加载数据
    G = load_graph(INPUT_FILE)
    print(f"正在加载子图文件: {SUBGRAPHS_FILE} ...")
    with open(SUBGRAPHS_FILE, 'r') as f:
        # json.load 会自动将其加载为 Python 字典
        subgraphs = json.load(f) 
    print(f"子图文件加载完毕，共 {len(subgraphs)} 个子图。")
    
    # 初始化并处理
    processor = SubgraphProcessor(G)
    
    # 将字典传递给处理函数
    result = processor.process_all_subgraphs(subgraphs)
    
    # 保存结果
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"处理完成，结果已保存到 {OUTPUT_FILE}")