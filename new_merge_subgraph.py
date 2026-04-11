import json
from typing import List, Dict, Tuple
import networkx as nx
from utils import load_graph  # <-- 需要从 utils.py 导入 load_graph
from typing import List, Dict, Set, Tuple, Optional

def load_paths_from_json(file_path: str) -> List[Tuple[List[str], List[str]]]:
    """从JSON文件加载路径数据 (输入格式仍为列表)"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    # 将路径转换为元组以便去重
    return [(tuple(path[0]), tuple(path[1])) for path in data]

def save_paths_as_dict_json(paths: List[Tuple[List[str], List[str]]], file_path: str) -> Dict[str, List[List]]:
    """
    将路径数据保存为字典格式 {"Subgraph_1": ...}
    并返回这个字典供后续处理
    """
    data_dict = {}
    for i, (nodes, edges) in enumerate(paths, 1):
        key = f"Subgraph_{i}"
        value = [list(nodes), list(edges)]
        data_dict[key] = value
    
    with open(file_path, 'w') as f:
        json.dump(data_dict, f, indent=2)
    
    return data_dict

def load_graph_and_get_edge_roles(gml_file: str) -> Dict[int, str]:
    """
    加载原始GML图，并返回一个从 Edge All_ID 到 role 的映射。
    """
    print(f"正在加载原始图 {gml_file} 以获取边的角色(role)...")
    try:
        G = load_graph(gml_file)
    except FileNotFoundError:
        print(f"错误: 找不到GML文件: {gml_file}")
        print("无法执行 'relation' 边折叠，请确保GML文件路径正确。")
        return {}
    except Exception as e:
        print(f"加载GML文件时出错: {e}")
        return {}

    edge_role_map = {}
    for u, v, key, data in G.edges(data=True, keys=True):
        if 'All_ID' in data:
            edge_id = data['All_ID']
            edge_role = data.get('role', 'action') # 默认为 'action'
            edge_role_map[edge_id] = edge_role
    
    print(f"成功加载，找到 {len(edge_role_map)} 条边的角色信息。")
    return edge_role_map

def fold_relation_edges(path: Tuple[List[int], List[int]], edge_role_map: Dict[int, str]) -> Optional[Tuple[Tuple[int], Tuple[int]]]:
    """
    对单个路径执行 'relation' 边折叠。
    使用与 SubgraphExtractor 相同的逻辑。
    """
    original_nodes, original_edges = path
    
    if not original_edges:
        return None

    new_nodes = [original_nodes[0]]
    new_edges = []
    
    i = 0
    while i < len(original_edges):
        edge_id = original_edges[i]
        edge_role = edge_role_map.get(edge_id, 'action') # 默认为 'action'
        
        if edge_role != 'relation':
            # 情况1: 这是一条 'action' 边
            new_edges.append(edge_id)
            new_nodes.append(original_nodes[i+1]) # 添加这条边的终点
            i += 1
        else:
            # 情况2: 这是一条 'relation' 边，需要处理边链
            start_of_chain_index = i
            
            # 找到连续 'relation' 边的末尾
            j = i
            while j < len(original_edges):
                edge_id_j = original_edges[j]
                if edge_role_map.get(edge_id_j, 'action') != 'relation':
                    break
                j += 1
            
            # 'relation' 边链的范围是 [i, j-1]
            # 'relation' 边链折叠后的终点是 original_nodes[j]
            
            if start_of_chain_index == 0:
                # 规则: 如果路径以 'relation' 边开头，用起点替代终点。
                # 起点(original_nodes[0])已经是new_nodes的唯一元素，所以我们什么都不用做，直接跳过这些边即可。
                pass
            else:
                # 规则: 其他情况，用终点替代起点。
                # 'relation' 边链的“起点”是前一条边的终点，即new_nodes的最后一个元素。
                # 我们用'relation'边链的终点来替换它。
                replacement_node = original_nodes[j]
                new_nodes[-1] = replacement_node
            
            # 从第一个非 'relation' 边（索引为j）继续处理
            i = j
    
    # 只有当处理后路径仍然有效（至少有一条边）时，才将其返回
    if new_edges:
        return (tuple(new_nodes), tuple(new_edges))
    else:
        return None

def merge_and_deduplicate_paths(file1: str, file2: str) -> List[Tuple[List[str], List[str]]]:
    """
    合并两个JSON文件中的路径并去重，返回排序后的路径列表。
    """
    print(f"开始合并文件: {file1} 和 {file2}")
    
    # 1. 加载两个文件中的路径
    paths1 = set(load_paths_from_json(file1))
    print(f"从 {file1} 加载了 {len(paths1)} 条路径")
    
    paths2 = set(load_paths_from_json(file2))
    print(f"从 {file2} 加载了 {len(paths2)} 条路径")
    
    # 2. 合并并去重
    merged_paths = paths1.union(paths2)
    print(f"合并后共有 {len(merged_paths)} 条唯一路径")
    
    # 3. 返回排序后的列表
    return sorted(list(merged_paths))

def main_merge_subgraph(graph, subgraph_save_path_no_relation, subgraph_realtion_path, merge_subgraph_path_no_relation, merge_subgraph_path_relation):
    # --- 文件路径配置 ---
    # 原始GML图 (必须，用于获取 'role' 信息)
    GML_FILE = "./Graph/Total/merged_graph_add_relationship.gml"

    # 输入文件1
    FILE_1 = "./Graph/Total/subgraph_only_action.json"
    # 输入文件2
    FILE_2 = "./subgraphs/all_subgraphs.json"
    
    # 输出文件1 (合并后，带relation边，字典格式)
    OUTPUT_MERGED_WITH_RELATIONS = "./subgraphs/merged_paths_with_relations.json"
    
    # 输出文件2 (折叠后，无relation边，字典格式，保留原始key)
    OUTPUT_FOLDED_NO_RELATIONS = "./subgraphs/merged_paths_no_relations.json"
    # ------------------------------------

    # 步骤 0: 加载边的角色信息
    edge_role_map = load_graph_and_get_edge_roles(graph)
    if not edge_role_map:
        print("无法继续执行，因为缺少边的角色信息。")
        exit(1)

    # 步骤 1: 合并两个输入文件
    merged_paths_list = merge_and_deduplicate_paths(subgraph_save_path_no_relation, subgraph_realtion_path)
    
    # 步骤 2: (实现你的第一个请求)
    # 将合并后的列表保存为 {"Subgraph_1": ...} 格式的字典
    print(f"\n正在保存合并后的字典到 {merge_subgraph_path_relation} ...")
    merged_paths_dict = save_paths_as_dict_json(merged_paths_list, merge_subgraph_path_relation)
    print(f"成功保存 {len(merged_paths_dict)} 条路径。")

    # 步骤 3: (实现你的第二个请求)
    # 在这个字典上进行 'relation' 边折叠，并保留原始key进行去重
    print(f"\n正在执行 'relation' 边折叠...")
    folded_paths_dict = {}
    seen_folded_paths = set() # 用于去重

    # 遍历刚刚创建的字典
    for subgraph_key, path_list in merged_paths_dict.items():
        # 将路径转为元组 (node_ids, edge_ids)
        path_tuple = (tuple(path_list[0]), tuple(path_list[1]))
        
        # 执行折叠
        folded_path_tuple = fold_relation_edges(path_tuple, edge_role_map)
        
        # 检查折叠后是否为空路径
        if folded_path_tuple:
            # 检查折叠后的路径是否已经见过 (去重)
            if folded_path_tuple not in seen_folded_paths:
                # 如果没见过，添加到 "seen" 集合
                seen_folded_paths.add(folded_path_tuple)
                # 并将它和它的 *原始key* 存入新字典
                folded_paths_dict[subgraph_key] = [list(folded_path_tuple[0]), list(folded_path_tuple[1])]

    print(f"折叠完成。原始路径: {len(merged_paths_dict)}，折叠后唯一路径: {len(folded_paths_dict)}")

    # 步骤 4: 保存折叠后的字典
    print(f"正在保存折叠后的字典到 {merge_subgraph_path_no_relation} ...")
    with open(merge_subgraph_path_no_relation, 'w') as f:
        json.dump(folded_paths_dict, f, indent=2)
    
    print("全部处理完成。")

if __name__ == "__main__":
    # --- 文件路径配置 ---
    # 原始GML图 (必须，用于获取 'role' 信息)
    GML_FILE = "./Graph/Total/merged_graph_add_relationship.gml"

    # 输入文件1
    FILE_1 = "./Graph/Total/subgraph_only_action.json"
    # 输入文件2
    FILE_2 = "./subgraphs/all_subgraphs.json"
    
    # 输出文件1 (合并后，带relation边，字典格式)
    OUTPUT_MERGED_WITH_RELATIONS = "./subgraphs/merged_paths_with_relations.json"
    
    # 输出文件2 (折叠后，无relation边，字典格式，保留原始key)
    OUTPUT_FOLDED_NO_RELATIONS = "./subgraphs/merged_paths_no_relations.json"
    # ------------------------------------

    # 步骤 0: 加载边的角色信息
    edge_role_map = load_graph_and_get_edge_roles(GML_FILE)
    if not edge_role_map:
        print("无法继续执行，因为缺少边的角色信息。")
        exit(1)

    # 步骤 1: 合并两个输入文件
    merged_paths_list = merge_and_deduplicate_paths(FILE_1, FILE_2)
    
    # 步骤 2: (实现你的第一个请求)
    # 将合并后的列表保存为 {"Subgraph_1": ...} 格式的字典
    print(f"\n正在保存合并后的字典到 {OUTPUT_MERGED_WITH_RELATIONS} ...")
    merged_paths_dict = save_paths_as_dict_json(merged_paths_list, OUTPUT_MERGED_WITH_RELATIONS)
    print(f"成功保存 {len(merged_paths_dict)} 条路径。")

    # 步骤 3: (实现你的第二个请求)
    # 在这个字典上进行 'relation' 边折叠，并保留原始key进行去重
    print(f"\n正在执行 'relation' 边折叠...")
    folded_paths_dict = {}
    seen_folded_paths = set() # 用于去重

    # 遍历刚刚创建的字典
    for subgraph_key, path_list in merged_paths_dict.items():
        # 将路径转为元组 (node_ids, edge_ids)
        path_tuple = (tuple(path_list[0]), tuple(path_list[1]))
        
        # 执行折叠
        folded_path_tuple = fold_relation_edges(path_tuple, edge_role_map)
        
        # 检查折叠后是否为空路径
        if folded_path_tuple:
            # 检查折叠后的路径是否已经见过 (去重)
            if folded_path_tuple not in seen_folded_paths:
                # 如果没见过，添加到 "seen" 集合
                seen_folded_paths.add(folded_path_tuple)
                # 并将它和它的 *原始key* 存入新字典
                folded_paths_dict[subgraph_key] = [list(folded_path_tuple[0]), list(folded_path_tuple[1])]

    print(f"折叠完成。原始路径: {len(merged_paths_dict)}，折叠后唯一路径: {len(folded_paths_dict)}")

    # 步骤 4: 保存折叠后的字典
    print(f"正在保存折叠后的字典到 {OUTPUT_FOLDED_NO_RELATIONS} ...")
    with open(OUTPUT_FOLDED_NO_RELATIONS, 'w') as f:
        json.dump(folded_paths_dict, f, indent=2)
    
    print("全部处理完成。")