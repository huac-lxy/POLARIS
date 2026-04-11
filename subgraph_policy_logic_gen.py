import json
import os
import networkx as nx
from typing import List, Dict, Any, Optional

# 假设你的 'utils.py' 文件在同一个目录或 Python 路径中
# 如果 'utils' 在不同位置，请相应调整
try:
    from utils import load_graph, parse_json_response
except ImportError:
    print("错误: 无法导入 'utils' 模块。")
    print("请确保 'utils.py' 文件与此脚本在同一目录中，")
    print("或已正确安装到您的 Python 环境中。")
    exit(1)

# --- 辅助函数 ---

def build_edge_info_map(G: nx.MultiDiGraph) -> Dict[int, Dict[str, Any]]:
    """
    遍历GML图一次，创建一个从 edge_All_ID 到其策略信息的快速查找字典。
    """
    print("正在构建边的 All_ID 映射图...")
    edge_map = {}
    for u, v, key, data in G.edges(data=True, keys=True):
        if 'All_ID' in data:
            edge_id = data['All_ID']
            edge_map[edge_id] = {
                'organization': data.get('organization'),
                'policy_index': data.get('policy_index'),
                'example_index': data.get('example_index')
            }
    print(f"边映射图构建完成，共找到 {len(edge_map)} 条边的信息。")
    return edge_map

def load_policy_logic_file(org_name: str, base_dir: str, cache: Dict[str, List[Dict]]) -> Optional[List[Dict]]:
    """
    加载并解析一个组织的策略逻辑文件。
    使用缓存(cache)来避免重复读取同一个文件。
    """
    if org_name in cache:
        return cache[org_name] # 从缓存返回

    # 按照你的描述构建文件路径
    file_path = os.path.join(base_dir, org_name, "policy_logic_save_1.txt")
    
    if not os.path.exists(file_path):
        print(f"错误: 策略文件未找到: {file_path}")
        cache[org_name] = None # 缓存失败，避免重复尝试
        return None
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 使用你指定的 parse_json_response 函数
        policy_data = parse_json_response(content)
        
        if not isinstance(policy_data, list):
             print(f"错误: 策略文件 {file_path} 未能解析为列表 (list)。")
             policy_data = None

        cache[org_name] = policy_data
        return policy_data
    except Exception as e:
        print(f"错误: 解析策略文件 {file_path} 时失败: {e}")
        cache[org_name] = None
        return None

# --- 主执行函数 (已重构) ---

def add_policy_data(target_json_file: str, subgraph_paths_file: str, gml_file: str, policy_logic_base_dir: str):
    """
    将策略和逻辑文本添加到目标JSON文件中。

    参数:
        target_json_file (str): (输入/输出) 你要更新的目标文件路径。
        subgraph_paths_file (str): (输入) 包含 Subgraph_X -> [nodes, edges] 映射的 JSON 文件路径。
        gml_file (str): (输入) GML 图文件路径。
        policy_logic_base_dir (str): (输入) 包含策略逻辑文件的根目录路径。
    """
    # 步骤 1: 加载 GML 图并构建边映射
    try:
        G = load_graph(gml_file)
    except FileNotFoundError:
        print(f"致命错误: 无法加载 GML 文件: {gml_file}")
        return
    edge_map = build_edge_info_map(G)

    # 步骤 2: 加载子图路径文件
    try:
        with open(subgraph_paths_file, 'r', encoding='utf-8') as f:
            subgraph_paths = json.load(f)
    except FileNotFoundError:
        print(f"致命错误: 无法加载子图路径文件: {subgraph_paths_file}")
        return

    # 步骤 3: 加载目标 JSON 文件
    try:
        with open(target_json_file, 'r', encoding='utf-8') as f:
            target_data = json.load(f)
    except FileNotFoundError:
        print(f"致命错误: 无法加载目标 JSON 文件: {target_json_file}")
        return

    # 步骤 4: 初始化缓存和错误计数器
    policy_file_cache = {}
    missing_path_count = 0
    missing_edge_count = 0
    missing_policy_count = 0

    print("\n开始处理子图，添加策略和逻辑文本...")
    
    # 遍历目标 JSON 中的每一个 Subgraph
    for subgraph_key, subgraph_value in target_data.items():
        
        policy_text_list = []
        logic_text_list = []

        # 步骤 4a: 在子图路径文件中查找对应的 Subgraph
        if subgraph_key not in subgraph_paths:
            print(f"警告: 在 {subgraph_paths_file} 中未找到 {subgraph_key} 的路径信息。")
            missing_path_count += 1
            subgraph_value["policy_text"] = []
            subgraph_value["logic_text"] = []
            continue # 跳到下一个 subgraph

        # 获取该子图的所有边 ID
        edge_ids = subgraph_paths[subgraph_key][1]

        # 步骤 4b: 遍历该子图的每一条边
        for edge_id in edge_ids:
            
            # 步骤 4c: 在 GML 边映射中查找边的信息
            if edge_id not in edge_map:
                print(f"警告: 在 GML 文件中未找到边 All_ID: {edge_id} (来自 {subgraph_key})。")
                missing_edge_count += 1
                continue # 跳到下一条边

            edge_info = edge_map[edge_id]
            org = edge_info.get('organization')
            policy_idx = edge_info.get('policy_index')
            example_idx = edge_info.get('example_index')

            # 检查 GML 中是否有必需的信息
            if org is None or policy_idx is None or example_idx is None:
                print(f"警告: 边 {edge_id} 缺少 'organization', 'policy_index', 或 'example_index' 属性。")
                missing_policy_count += 1
                continue # 跳到下一条边
            
            # 步骤 4d: 加载对应的策略文件
            policy_data_list = load_policy_logic_file(org, policy_logic_base_dir, policy_file_cache)

            if policy_data_list is None:
                print(f"警告: 无法加载 {org} 的策略文件 (由边 {edge_id} 请求)。")
                missing_policy_count += 1
                continue # 跳到下一条边

            # 步骤 4e: 根据索引提取文本
            try:
                # 确保 policy_index 是整数
                policy_idx = int(policy_idx)
                
                # 检查策略索引是否有效
                if not (0 <= policy_idx < len(policy_data_list)):
                    print(f"错误: 边 {edge_id} 的 policy_index ({policy_idx}) 超出范围 (0-{len(policy_data_list)-1})。")
                    missing_policy_count += 1
                    continue

                policy_obj = policy_data_list[policy_idx]

                # 1. 提取 Policy Text (Original_Policy)
                policy_text = policy_obj.get("Original_Policy")
                if policy_text:
                    policy_text_list.append(policy_text)
                
                # 2. 提取 Logic Text (根据 example_index)
                # 确保 example_index 是整数
                example_idx = int(example_idx)
                
                if example_idx == -1:
                    # 主句逻辑
                    logic_text = policy_obj.get("Main_Clause_Logical", {}).get("new_Logical")
                else:
                    # 例句逻辑
                    example_logics = policy_obj.get("Example_Sentences_Logical", [])
                    if 0 <= example_idx < len(example_logics):
                        logic_text = example_logics[example_idx].get("new_Logical")
                    else:
                        print(f"错误: 边 {edge_id} 的 example_index ({example_idx}) 超出例句范围 (0-{len(example_logics)-1})。")
                        logic_text = None

                if logic_text:
                    logic_text_list.append(logic_text)
                
            except (ValueError, TypeError) as e:
                print(f"错误: 处理边 {edge_id} 的索引时出错: {e}")
                missing_policy_count += 1
            except Exception as e:
                print(f"未知错误: 处理边 {edge_id} 时: {e}")
                missing_policy_count += 1

        # 步骤 4f: 将收集到的列表（可能为空）添加到目标数据中
        # 使用 set 去重，然后再转回 list
        subgraph_value["policy_text"] = list(set(policy_text_list))
        subgraph_value["logic_text"] = list(set(logic_text_list))

    # 步骤 5: 打印总结并保存回文件
    print("\n--- 处理完成 ---")
    print(f"在路径文件中未找到的 Subgraph: {missing_path_count}")
    print(f"在 GML 中未找到的边 ID: {missing_edge_count}")
    print(f"GML或策略文件中信息缺失/错误: {missing_policy_count}")
    
    try:
        with open(target_json_file, 'w', encoding='utf-8') as f:
            json.dump(target_data, f, indent=2, ensure_ascii=False)
        print(f"\n成功将更新后的数据保存回: {target_json_file}")
    except Exception as e:
        print(f"致命错误: 保存文件 {target_json_file} 失败: {e}")

# 当此脚本被直接运行时，执行以下代码
if __name__ == "__main__":
    # --- 文件路径配置 (仅用于直接运行此脚本) ---
    TARGET_FILE = "./al/new_no_logic/2/gguf/question/filtered_harmful_scenarios.json" 
    PATHS_FILE = "./al/new_no_logic/2/subgraph/merge_subgraph_no_relation.json"
    GRAPH_FILE = "./al/new_no_logic/2/Graph/merged_graph_all_policy.gml"
    POLICY_DIR = "./al/gguf_output/output/"
    
    # 调用主函数并传入参数
    add_policy_data(
        target_json_file=TARGET_FILE,
        subgraph_paths_file=PATHS_FILE,
        gml_file=GRAPH_FILE,
        policy_logic_base_dir=POLICY_DIR
    )
