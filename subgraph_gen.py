import json
import os
import random
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Set, Tuple, Optional

import networkx as nx
from utils import load_graph


class SubgraphExtractor:
    def __init__(self, graph: nx.MultiDiGraph, output_path):
        """初始化子图提取器
        
        参数:
            graph: 输入的有向多重图
            output_dir: 输出目录路径
        """
        self.original_graph = graph.copy()
        #self.output_dir = output_dir
        # os.makedirs(self.output_dir, exist_ok=True)
        
        # 定义输出文件路径
        self.subgraphs_file = output_path
        self.progress_file = "./subgraphs/progress.json"
        
        # 初始化数据结构
        self.subgraphs = []
        self.visited_paths = set()
        self.processed_nodes = set()
        self.stop_flag = False
        self.lock = threading.Lock()
    
    def _remove_axiom_nodes(self):
        """删除所有node_type='axiom'的节点及其相关边"""
        axiom_nodes = [n for n, attr in self.original_graph.nodes(data=True) 
                      if attr.get('node_type') == 'axiom']
        self.original_graph.remove_nodes_from(axiom_nodes)
        print(f"已删除 {len(axiom_nodes)} 个axiom节点")
    
    def _create_all_id_graph(self) -> nx.MultiDiGraph:
        """创建新图，节点名和边名使用All_ID值"""
        new_graph = nx.MultiDiGraph()
        
        # 添加节点（使用All_ID作为节点名）
        for node, attrs in self.original_graph.nodes(data=True):
            if 'All_ID' not in attrs:
                raise ValueError(f"节点 {node} 缺少All_ID属性")
            new_graph.add_node(attrs['All_ID'])
        
        # 添加边（使用All_ID作为边标识）
        for u, v, key, attrs in self.original_graph.edges(data=True, keys=True):
            if 'All_ID' not in attrs:
                raise ValueError(f"边 ({u},{v},{key}) 缺少All_ID属性")
            new_graph.add_edge(
                self.original_graph.nodes[u]['All_ID'],
                self.original_graph.nodes[v]['All_ID'],
                key=attrs['All_ID'],
                role=attrs.get('role', '')
            )
        
        return new_graph
    
    def _random_walk(self, start_node, max_edges: int = 8, max_paths_per_node: int = 5,
                    min_action_edges: int = 2, max_action_edges: int = 5):
        """
        从起始节点开始随机游走，每个节点最多找到max_paths_per_node条路径
        返回所有符合条件的路径
        """
        paths = []
        queue = deque()
        
        # 初始状态：(当前节点, 节点路径, 边路径, 已使用边, action边计数)
        queue.append((start_node, [start_node], [], set(), 0))
        
        while queue and len(paths) < max_paths_per_node and not self.stop_flag:
            current_node, node_path, edge_path, used_edges, action_count = queue.popleft()
            
            # 获取当前节点的所有出边并随机打乱顺序
            edges = list(self.graph.out_edges(current_node, keys=True))
            random.shuffle(edges)
            
            for _, neighbor, edge_id in edges:
                if self.stop_flag or len(paths) >= max_paths_per_node:
                    break
                
                if edge_id in used_edges:
                    continue
                
                edge_role = self.graph.edges[current_node, neighbor, edge_id]['role']
                new_action_count = action_count + (1 if edge_role == 'action' else 0)
                
                # 创建新路径状态
                new_node_path = node_path + [neighbor]
                new_edge_path = edge_path + [edge_id]
                new_used_edges = used_edges.copy()
                new_used_edges.add(edge_id)
                
                # 检查路径是否满足条件
                if (len(new_edge_path) >= 1 and 
                    min_action_edges <= new_action_count <= max_action_edges):
                    
                    path_key = (tuple(new_node_path), tuple(new_edge_path))
                    if path_key not in self.visited_paths:
                        with self.lock:
                            self.visited_paths.add(path_key)
                            paths.append((list(new_node_path), list(new_edge_path)))
                
                # 继续扩展路径
                if (len(new_edge_path) < max_edges and 
                    new_action_count <= max_action_edges):
                    queue.append((neighbor, new_node_path, new_edge_path, new_used_edges, new_action_count))
        
        return paths
    
    def _process_relation_edges(self):
        """
        处理所有路径中的relation边，采用更健壮的逻辑重构路径：
        - 遍历原始路径，一次构建一条新的、经过处理的路径。
        - 遇到 'action' (或任何非 'relation') 边时，直接添加到新路径中。
        - 遇到 'relation' 边时，向前看并跳过整个连续的 'relation' 边链，
          根据规则修改新路径的最后一个节点，然后从第一个非 'relation' 边继续处理。
        """
        processed_subgraphs = []
        
        for subgraph in self.subgraphs:
            original_nodes, original_edges = subgraph
            
            # 如果原始路径没有边，则跳过
            if not original_edges:
                continue

            # 初始化新路径，总是从原始的第一个节点开始
            new_nodes = [original_nodes[0]]
            new_edges = []
            
            i = 0
            while i < len(original_edges):
                # 获取当前边的原始数据
                edge_id = original_edges[i]
                u, v = original_nodes[i], original_nodes[i+1]
                edge_data = self._get_edge_data(u, v, edge_id)
                
                if edge_data['role'] != 'relation':
                    # 情况1: 这是一条 'action' 边（或其它非relation边），直接保留
                    new_edges.append(edge_id)
                    new_nodes.append(v) # 添加这条边的终点
                    i += 1
                else:
                    # 情况2: 这是一条 'relation' 边，需要处理边链
                    start_of_chain_index = i
                    
                    # 找到连续 'relation' 边的末尾
                    j = i
                    while j < len(original_edges):
                        edge_data_j = self._get_edge_data(original_nodes[j], original_nodes[j+1], original_edges[j])
                        if edge_data_j['role'] != 'relation':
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
            
            # 只有当处理后路径仍然有效（至少有一条边）时，才将其添加
            if new_edges:
                processed_subgraphs.append([new_nodes, new_edges])
        
        self.subgraphs = processed_subgraphs
    
    def _get_edge_data(self, u, v, edge_id):
        """获取边的属性数据"""
        for _, neighbor, key, attrs in self.graph.edges(u, data=True, keys=True):
            if neighbor == v and key == edge_id:
                return attrs
        raise ValueError(f"找不到边 ({u},{v},{edge_id})")
    
    def _save_progress(self):
        """保存进度以便断点续传"""
        # 在访问共享资源 self.visited_paths 之前获取锁
        with self.lock:
            # 在锁的保护下安全地创建 visited_paths 的副本
            visited_paths_copy = [list(p) for p in self.visited_paths]

        # 现在可以在锁之外安全地处理副本和其他数据
        progress = {
            'processed_nodes': list(self.processed_nodes),
            'visited_paths': visited_paths_copy,
            'subgraphs': self.subgraphs
        }
        with open(self.progress_file, 'w') as f:
            json.dump(progress, f)
        
    def _load_progress(self) -> bool:
        """加载进度"""
        if not os.path.exists(self.progress_file):
            return False
        
        try:
            with open(self.progress_file, 'r') as f:
                progress = json.load(f)
            
            self.processed_nodes = set(progress['processed_nodes'])
            self.visited_paths = set(tuple(p) for p in progress['visited_paths'])
            self.subgraphs = progress['subgraphs']
            
            print(f"从上次运行中加载进度，已处理 {len(self.processed_nodes)} 个节点")
            return True
        except Exception as e:
            print(f"加载进度出错: {e}")
            return False
    
    def extract_subgraphs(self, max_edges: int = 8, max_paths: int = 100,
                        min_action_edges: int = 2, max_action_edges: int = 4,
                        max_paths_per_node: int = 5, resume: bool = False,
                        num_threads: int = 4):
        """
        主函数：提取所有子图
        
        参数:
            max_edges: 路径最大边数
            max_paths: 最大路径数量
            min_action_edges: 最少action边数量
            max_action_edges: 最多action边数量
            max_paths_per_node: 每个节点最多找多少条路径
            resume: 是否从上次运行恢复
            num_threads: 线程数
        """
        start_time = time.time()
        
        # 1. 删除axiom节点
        self._remove_axiom_nodes()
        
        # 2. 创建使用All_ID作为标识的新图
        self.graph = self._create_all_id_graph()
        print(f"处理后图信息 - 节点数: {self.graph.number_of_nodes()}, 边数: {self.graph.number_of_edges()}")
        
        # 3. 加载进度或初始化
        if resume and self._load_progress():
            print(f"从上次运行恢复，已找到 {len(self.subgraphs)} 个子图")
        else:
            self.processed_nodes = set()
            self.visited_paths = set()
            self.subgraphs = []
            self.stop_flag = False
        
        print("开始随机游走查找子图...")
        nodes = [n for n in self.graph.nodes() if n not in self.processed_nodes]
        random.shuffle(nodes)  # 随机打乱节点顺序
        
        try:
            with ThreadPoolExecutor(max_workers=num_threads) as executor:
                while len(self.subgraphs) < max_paths and nodes and not self.stop_flag:
                    # 每次选择一批节点处理
                    batch_size = min(num_threads * 2, len(nodes))
                    batch_nodes = nodes[:batch_size]
                    nodes = nodes[batch_size:]
                    
                    futures = []
                    for node in batch_nodes:
                        futures.append(executor.submit(
                            self._process_node,
                            node,
                            max_edges,
                            max_paths_per_node,
                            min_action_edges,
                            max_action_edges
                        ))
                    
                    for future in as_completed(futures):
                        if self.stop_flag or len(self.subgraphs) >= max_paths:
                            break
                        
                        node, paths = future.result()
                        with self.lock:
                            self.processed_nodes.add(node)
                            self.subgraphs.extend(paths)
                        
                        if len(self.subgraphs) >= max_paths:
                            print(f"已达到最大路径数量 {max_paths}，停止搜索")
                            self.stop_flag = True
                            break
                        
                        if len(self.processed_nodes) % 10 == 0:
                            self._save_progress()
                            print(f"已处理 {len(self.processed_nodes)} 个节点，找到 {len(self.subgraphs)} 个子图")
                    
                    # 如果还有节点未处理但已经用完当前批次，重新打乱节点顺序
                    if nodes and len(self.subgraphs) < max_paths and not self.stop_flag:
                        random.shuffle(nodes)
                        
        except KeyboardInterrupt:
            print("用户中断执行，保存进度...")
            self.stop_flag = True
        finally:
            # 保存最终结果
            with open("./subgraphs/test.json", 'w') as f:
                json.dump(self.subgraphs[:max_paths], f, indent=2)
            # 处理relation边
            print("开始处理relation边...")
            #self._process_relation_edges()
            
            # 保存最终结果
            with open(self.subgraphs_file, 'w') as f:
                json.dump(self.subgraphs[:max_paths], f, indent=2)
            
            elapsed = time.time() - start_time
            print(f"\n完成时间: {elapsed:.2f}秒")
            print(f"总子图数量: {len(self.subgraphs)}")
            print(f"结果已保存到 {self.subgraphs_file}")
    
    def _process_node(self, node, max_edges, max_paths_per_node, min_action_edges, max_action_edges):
        """处理单个节点的随机游走"""
        if self.stop_flag:
            return node, []
        
        paths = self._random_walk(
            node,
            max_edges=max_edges,
            max_paths_per_node=max_paths_per_node,
            min_action_edges=min_action_edges,
            max_action_edges=max_action_edges
        )
        return node, paths


if __name__ == "__main__":
    # 加载图
    import threading  # 新增导入
    
    # 创建测试图
    G = nx.MultiDiGraph()
    
    # 添加节点
    G.add_node(1, All_ID=101, node_type="normal")
    G.add_node(2, All_ID=102, node_type="axiom")  # 这个节点将被删除
    G.add_node(3, All_ID=103, node_type="normal")
    G.add_node(4, All_ID=104, node_type="normal")
    
    # 添加边
    G.add_edge(1, 3, All_ID=201, role="action")
    G.add_edge(1, 3, All_ID=202, role="relation")
    G.add_edge(3, 4, All_ID=203, role="action")
    G.add_edge(4, 1, All_ID=204, role="relation")
    G.add_edge(1, 1, All_ID=205, role="action")  # 自循环

    #G = load_graph("./Graph/merged_graph.gml")
    #G = load_graph("./Graph/graph_with_relations_processed.gml")
    G = load_graph("./Graph/Total/merged_graph_add_relationship.gml")
    
    # 创建子图提取器实例
    extractor = SubgraphExtractor(G)
    
    # 用户输入参数
    resume = input("从上次运行恢复? (y/n): ").lower() == 'y'
    max_paths = int(input("输入最大路径数量(默认100): ") or 100)
    min_action = int(input("输入最少action边数量(默认2): ") or 2)
    max_action = int(input("输入最多action边数量(默认4): ") or 4)
    max_edges = int(input("输入路径最大边数(默认8): ") or 8)
    paths_per_node = int(input("输入每个节点最多找多少条路径(默认5): ") or 5)
    threads = int(input("输入线程数(默认4): ") or 4)
    
    # 执行子图提取
    extractor.extract_subgraphs(
        max_edges=max_edges,
        max_paths=max_paths,
        min_action_edges=min_action,
        max_action_edges=max_action,
        max_paths_per_node=paths_per_node,
        resume=resume,
        num_threads=threads
    )
