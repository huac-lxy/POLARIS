import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import networkx as nx
from tqdm import tqdm
from typing import List, Dict, Set, Tuple
from utils import load_graph
from collections import defaultdict

class GraphProcessor:
    def __init__(self, graph: nx.MultiDiGraph):
        self.original_graph = graph
        self.processed_graph = None
        self.all_paths = []
        self.final_paths = []
        
    def remove_axiom_nodes(self):
        """删除所有node_type='axiom'的节点及其相关边"""
        nodes_to_remove = [n for n, attr in self.original_graph.nodes(data=True) 
                          if attr.get('node_type') == 'axiom']
        self.original_graph.remove_nodes_from(nodes_to_remove)
        print(f"已删除 {len(nodes_to_remove)} 个axiom节点")
        
    def create_all_id_graph(self):
        """创建新图，节点名为All_ID，边名为All_ID"""
        new_graph = nx.MultiDiGraph()
        
        # 添加节点
        for node, attr in self.original_graph.nodes(data=True):
            if 'All_ID' not in attr:
                raise ValueError(f"节点 {node} 缺少All_ID属性")
            new_graph.add_node(attr['All_ID'])
        
        # 添加边
        for u, v, key, attr in self.original_graph.edges(data=True, keys=True):
            if 'All_ID' not in attr:
                raise ValueError(f"边 ({u},{v},{key}) 缺少All_ID属性")
            new_graph.add_edge(
                self.original_graph.nodes[u]['All_ID'],
                self.original_graph.nodes[v]['All_ID'],
                key=attr['All_ID'],
                role=attr.get('role', '')
            )
        
        self.processed_graph = new_graph
        
    def remove_relation_edges(self):
        """删除所有role='relation'的边"""
        edges_to_remove = [(u, v, k) for u, v, k, attr in self.processed_graph.edges(data=True, keys=True)
                          if attr.get('role') == 'relation']
        self.processed_graph.remove_edges_from(edges_to_remove)
        print(f"已删除 {len(edges_to_remove)} 条relation边")
        
    def find_all_paths(self):
        """使用改进的方法找到所有可能的路径"""
        print("开始查找所有路径...")
        self.all_paths = self._find_all_paths(self.processed_graph)
        print(f"共找到 {len(self.all_paths)} 条基本路径")
        
    def _find_all_paths(self, graph: nx.MultiDiGraph):
        """找出图中的所有路径（不限制action边的数量）"""
        all_paths = []
        visited_nodes = set()
        
        # 遍历图中的每个节点作为起始点
        for source in tqdm(graph.nodes(), desc="处理节点"):
            if source in visited_nodes:
                continue
                
            queue = deque()
            queue.append(([source], [], set()))
            
            while queue:
                node_list, edge_list, used_edges = queue.popleft()
                current_node = node_list[-1]
                
                # 只要路径长度大于1（即至少有一条边），就视为有效路径
                if len(edge_list) > 0:
                    all_paths.append((list(node_list), list(edge_list)))
                
                for _, neighbor, edge_key in graph.out_edges(current_node, keys=True):
                    edge_id = edge_key  # 因为我们用All_ID作为边标识
                    
                    if edge_id not in used_edges:
                        new_node_list = node_list + [neighbor]
                        new_edge_list = edge_list + [edge_id]
                        new_used_edges = used_edges.copy()
                        new_used_edges.add(edge_id)
                        queue.append((new_node_list, new_edge_list, new_used_edges))
            
            visited_nodes.add(source)
        
        # 去重处理
        unique_paths = list({(tuple(nodes), tuple(edges)) for nodes, edges in all_paths})
        return [[list(nodes), list(edges)] for nodes, edges in unique_paths]
    
    
    def expand_paths_with_substitutions(self):
        """扩展路径，通过节点替代生成新路径"""
        # 构建关系映射：哪些节点可以通过relation边替代
        relation_map = defaultdict(list)
        for u, v, key, attr in self.original_graph.edges(data=True, keys=True):
            if attr.get('role') == 'relation':
                relation_map[v].append(u)
        
        print("开始扩展路径...")
        self.final_paths = []
        
        with ThreadPoolExecutor() as executor:
            futures = []
            for path in self.all_paths:
                futures.append(executor.submit(
                    self._expand_single_path,
                    path,
                    relation_map
                ))
            
            for future in tqdm(as_completed(futures), total=len(self.all_paths), desc="扩展路径"):
                self.final_paths.extend(future.result())
        
        print(f"扩展后共得到 {len(self.final_paths)} 条路径")
    
    def _expand_single_path(self, path, relation_map):
        """扩展单条路径"""
        expanded_paths = [path]
        node_path, edge_path = path
        
        # 检查路径中每个节点是否可以替换
        for i in range(len(node_path)):
            current_node = node_path[i]
            if current_node in relation_map:
                # 获取所有可以替代当前节点的节点
                substitutes = relation_map[current_node]
                for sub in substitutes:
                    # 创建新路径
                    new_node_path = node_path.copy()
                    new_node_path[i] = sub
                    
                    # 检查新路径是否有效（边仍然存在）
                    if self._is_valid_path(new_node_path, edge_path):
                        expanded_paths.append([new_node_path, edge_path.copy()])
        
        return expanded_paths
    
    def _is_valid_path(self, node_path, edge_path):
        """检查路径是否有效（边是否存在）"""
        for i in range(len(edge_path)):
            u = node_path[i]
            v = node_path[i+1]
            edge_id = edge_path[i]
            
            if not self.processed_graph.has_edge(u, v, key=edge_id):
                return False
        return True
    
    def save_to_json(self, filename):
        """保存结果到JSON文件"""
        with open(filename, 'w') as f:
            json.dump(self.final_paths, f, indent=2)
    
    def process(self, output_file):
        """处理图的完整流程"""
        # 1. 删除axiom节点
        self.remove_axiom_nodes()
        
        # 2. 创建All_ID图
        self.create_all_id_graph()
        
        # 3. 删除relation边
        self.remove_relation_edges()
        
        # 4. 查找所有路径
        self.find_all_paths()
        
        # 5. 扩展路径
        self.expand_paths_with_substitutions()
        
        # 6. 保存结果
        self.save_to_json(output_file)
        
        print(f"处理完成，共找到 {len(self.final_paths)} 条路径")

if __name__ == "__main__":
    # 加载图
    G = load_graph("./Graph/Total/merged_graph_add_relationship.gml")
    
    # 创建处理器并处理图
    processor = GraphProcessor(G)
    processor.process("./Graph/Total/subgraph_only_action.json")