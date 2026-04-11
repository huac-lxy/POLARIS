# utils.py
import json
import logging
import networkx as nx
from typing import List, Dict, Any, Tuple
import re
import os

# 修复],}前面的 
def fix_trailing_comma(json_str):
    # Replace problematic trailing commas before closing brackets or braces
    fixed_str = re.sub(r',\s*}', '}', json_str)     # s* 能匹配逗号后的空格（如 , } 或 ,\n]）
    fixed_str = re.sub(r',\s*\]', ']', fixed_str)
    return fixed_str

def parse_json_response(s):
    if not s:
        logging.error("Input to parse_json_response is None or empty.")
        return []
    # Extract content between code fences
    pattern = r'```(?:json)?\n([\s\S]*?)\n```'      # ``` 代码快标记
    match = re.search(pattern, s)
    #print(match)
    if match:
        json_str = match.group(1)
        # print(json_str)
        # Fix trailing commas
        json_str = fix_trailing_comma(json_str)
        # Replace Python-style None with JSON-style null
        json_str = re.sub(r'\bNone\b', 'null', json_str)
        # print(json_str) 
        try:
            # Parse the JSON string
            #print(json_str)
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            # print(match)
            # print("1111111111111111111111111111111111111111111111111111")
            print(f"JSON parsing error: {e}")
            return []
    logging.warning("No JSON content found in the input string.")
    return []

def parse_json_response_one(s):
    if not s:
        logging.error("Input to parse_json_response is None or empty.")
        return {}

    # 提取代码块中的内容
    pattern = r'```json\s*([\s\S]+?)```'
    match = re.search(pattern, s)
    
    if match:
        json_str = match.group(1).strip()
        # 清理 JSON 字符串
        json_str = fix_trailing_comma(json_str)
        json_str = re.sub(r'\bNone\b', 'null', json_str)
        
        try:
            # 解析 JSON
            data = json.loads(json_str)
            # 如果是列表且不为空，返回第一个元素
            if isinstance(data, list) and len(data) > 0:
                return data[0]  # 直接返回第一个元素，不需要再次解析
            # 如果是单个对象，直接返回
            elif isinstance(data, dict):
                return data  # 直接返回字典对象，不需要再次解析
            else:
                return {}
        except json.JSONDecodeError as e:
            print(f"JSON 解析错误: {e}")
            print(f"JSON 字符串: {json_str}")
            return {}

    logging.warning("未找到 JSON 内容")
    return {}

def save_json(data: List[Dict[str, Any]], filepath: str):
    """Saves data to a JSON file."""
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logging.info(f"Successfully saved data to {filepath}")
    except IOError as e:
        logging.error(f"Error saving data to {filepath}: {e}")

def load_json(filepath: str) -> List[Dict[str, Any]]:
    """Loads data from a JSON file."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logging.info(f"Successfully loaded data from {filepath}")
        return data
    except FileNotFoundError:
        logging.error(f"File not found: {filepath}")
        return []
    except json.JSONDecodeError as e:
        logging.error(f"Error decoding JSON from {filepath}: {e}")
        return []
    except IOError as e:
        logging.error(f"Error loading data from {filepath}: {e}")
        return []

def save_jsonl(data: List[Dict[str, Any]], filepath: str):
    """Saves data to a JSON Lines file."""
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        logging.info(f"Successfully saved data to {filepath}")
    except IOError as e:
        logging.error(f"Error saving data to {filepath}: {e}")

def load_jsonl(filepath: str) -> List[Dict[str, Any]]:
    """Loads data from a JSON Lines file."""
    data = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data.append(json.loads(line.strip()))
                except json.JSONDecodeError as e:
                    logging.warning(f"Skipping invalid line in {filepath}: {line.strip()} - Error: {e}")
        logging.info(f"Successfully loaded {len(data)} items from {filepath}")
        return data
    except FileNotFoundError:
        logging.error(f"File not found: {filepath}")
        return []
    except IOError as e:
        logging.error(f"Error loading data from {filepath}: {e}")
        return []

# 保证节点和边属性是字符串
def convert_attrs_to_str(G):
    for n, data in G.nodes(data=True):
        for k, v in list(data.items()):
            if isinstance(v, (list, dict)):
                data[k] = json.dumps(v, ensure_ascii=False)
    for u, v, data in G.edges(data=True):
        for k, v2 in list(data.items()):
            if isinstance(v2, (list, dict)):
                data[k] = json.dumps(v2, ensure_ascii=False)
    return G

# 将NetworkX图导到文件
def export_graph(graph: nx.DiGraph, output_path: str):
    """Export the graph to a file in specified format."""
    logging.info(f"Exporting graph to {output_path}...")

    directory = os.path.dirname(output_path)
    
    # 如果目录不存在，则创建它
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

    graph = convert_attrs_to_str(graph)
    # Before exporting the graph
    for node, data in graph.nodes(data=True):
        # Replace None values with strings in node attributes
        # print(node)
        # print(data)
        for key, value in data.items():
            if value is None:
                data[key] = "none"  # or ""
        # print(node)
        # print(data)

    for u, v, data in graph.edges(data=True):
        # Replace None values with strings in edge attributes
        for key, value in data.items():
            if value is None:
                data[key] = "none"  # or ""
    
    # Determine export format based on file extension
    if output_path.endswith('.gml'):
        # for node, data in graph.nodes(data=True):
        # Replace None values with strings in node attributes
            # print(node)
            # print(data)
        # print("1111111111111111111111111111111111")
        # print(graph.nodes())
        nx.write_gml(graph, output_path)
    elif output_path.endswith('.graphml'):
        nx.write_graphml(graph, output_path)
    elif output_path.endswith('.json'):
        from networkx.readwrite import json_graph
        import json
        with open(output_path, 'w') as f:
            json.dump(json_graph.node_link_data(graph), f, indent=2)
    else:
        # Default to GML format
        nx.write_gml(graph, output_path)
    
    logging.info(f"Graph exported successfully to {output_path}")

'''
def load_graph(filepath: str) -> nx.Graph:
    """Loads a NetworkX graph from a file."""
    try:
        graph = nx.read_gml(filepath)
        logging.info(f"Successfully loaded graph from {filepath}")
        # Ensure node attributes are correctly typed if needed after loading GML
        for node, data in graph.nodes(data=True):
             # Example: convert type back if it was stored as string
             if 'node_type' in data and isinstance(data['node_type'], str):
                 pass # Add type conversion if necessary
        return graph
    except FileNotFoundError:
        logging.error(f"Graph file not found: {filepath}")
        return nx.Graph()
    except IOError as e:
        logging.error(f"Error loading graph from {filepath}: {e}")
        return nx.Graph()
    except Exception as e:
         logging.error(f"An unexpected error occurred loading graph: {e}")
         return nx.Graph()
'''

def load_graph(filepath: str) -> nx.Graph:
    """Loads a NetworkX graph from a file and自动恢复属性中的列表."""
    try:
        graph = nx.read_gml(filepath)
        logging.info(f"Successfully loaded graph from {filepath}")
        # 自动恢复属性
        list_like_keys = ["attributes", "instance", "condition", "condition_instance"]
        for node, data in graph.nodes(data=True):
            for key in list_like_keys:
                if key in data and isinstance(data[key], str):
                    try:
                        # 尝试用json.loads恢复
                        data[key] = json.loads(data[key])
                    except Exception:
                        pass  # 保持原样
        for u, v, data in graph.edges(data=True):
            for key in list_like_keys:
                if key in data and isinstance(data[key], str):
                    try:
                        data[key] = json.loads(data[key])
                    except Exception:
                        pass
        return graph
    except FileNotFoundError:
        logging.error(f"Graph file not found: {filepath}")
        return nx.Graph()
    except IOError as e:
        logging.error(f"Error loading graph from {filepath}: {e}")
        return nx.Graph()
    except Exception as e:
        logging.error(f"An unexpected error occurred loading graph: {e}")
        return nx.Graph()