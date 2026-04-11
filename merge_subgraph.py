import json
from typing import List, Dict, Tuple

def load_paths_from_json(file_path: str) -> List[Tuple[List[str], List[str]]]:
    """从JSON文件加载路径数据"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    # 将路径转换为元组以便去重
    return [(tuple(path[0]), tuple(path[1])) for path in data]

def save_paths_to_json(paths: List[Tuple[List[str], List[str]]], file_path: str):
    """将路径数据保存到JSON文件"""
    # 转换回列表格式
    data = [[list(nodes), list(edges)] for nodes, edges in paths]
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)

def merge_and_deduplicate_paths(file1: str, file2: str, output_file: str):
    """
    合并两个JSON文件中的路径并去重
    
    参数:
        file1: 第一个JSON文件路径
        file2: 第二个JSON文件路径
        output_file: 输出文件路径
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
    
    # 3. 保存结果
    save_paths_to_json(sorted(merged_paths), output_file)
    print(f"结果已保存到 {output_file}")

if __name__ == "__main__":
    # 示例用法
    file1 = "./Graph/Total/subgraph_only_action.json"
    file2 = "./subgraphs/all_subgraphs.json"
    output_file = "./subgraphs/merged_paths.json"
    
    merge_and_deduplicate_paths(file1, file2, output_file)