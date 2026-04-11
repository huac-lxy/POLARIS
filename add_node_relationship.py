import os
import pickle
import signal
import sys
import time
import networkx as nx
from typing import Dict, List, Set, Tuple, Any
import itertools
from collections import defaultdict
import logging
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from prompt import SIMILAR_TO_PROMPT, CONTAINS_PROMPT
from llms import LLMClient
from gen_logic_batch import get_llm_client
from utils import load_graph, export_graph, parse_json_response

# 配置日志记录
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class NodeRelationBuilder:
    def __init__(self, G: nx.MultiDiGraph, llm_client: LLMClient = None, checkpoint_dir: str = "./add_node_relationship/checkpoints"):
        """
        初始化关系构建器
        
        参数:
            G: 知识图谱
            llm_client: 大模型客户端
            checkpoint_dir: 断点保存目录
        """
        self.G = G
        self.llm = llm_client if llm_client else get_llm_client("gpt-4o")
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # 处理参数配置
        self.current_batch_size = 50  # 当前节点批次大小
        self.other_batch_size = 50    # 其他节点批次大小
        self.relation_types = ["contains", "similar_to"]  # 支持的关系类型
        self.prompts = {
            "contains": CONTAINS_PROMPT,
            "similar_to": SIMILAR_TO_PROMPT
        }
        
        # 状态跟踪变量
        self._shutdown_flag = False
        self._processed_batches: Set[str] = set()  # 已处理的批次
        self._completed_relations: Set[str] = set()  # 已完成的关系类型
        self._current_batch_index = 0  # 当前处理的批次索引
        self._last_save_time = None    # 上次保存时间
        self._start_time = time.time() # 开始时间
        self._processed_count = 0  # 已处理批次计数
        self._total_start_time = time.time()  # 整个任务开始时间
        
        # 进度跟踪
        self._global_processed = 0
        self._global_total = 0
        
        # 初始化节点数据
        self.all_concept_nodes = self._collect_all_concept_nodes()
        
        # 设置信号处理
        signal.signal(signal.SIGINT, self._handle_interrupt)
        signal.signal(signal.SIGTERM, self._handle_interrupt)

    def _handle_interrupt(self, signum, frame):
        """处理中断信号"""
        logger.warning(f"接收到中断信号({signum})，正在保存状态...")
        self._shutdown_flag = True
        self._save_checkpoint()
        sys.exit(1)

    def _collect_all_concept_nodes(self) -> List[Dict]:
        """收集图中所有概念节点"""
        nodes = []
        for node_name, data in self.G.nodes(data=True):
            if data.get('node_type') == 'concept' and 'All_ID' in data and not self._shutdown_flag:
                nodes.append({
                    "NodeName": node_name,
                    "attributes": data.get('attributes', []),
                    "All_ID": data['All_ID']
                })
        
        # 计算总批次数量用于进度显示
        total_nodes = len(nodes)
        main_batches = (total_nodes + self.current_batch_size - 1) // self.current_batch_size
        other_batches_per_main = (total_nodes + self.other_batch_size - 1) // self.other_batch_size
        self._total_batches = main_batches * other_batches_per_main * len(self.relation_types)
        
        return nodes

    def _prepare_batch_prompt(self, relation_type: str, current_nodes: List[Dict], other_nodes: List[Dict]) -> str:
        """准备批次处理的提示词"""
        current_data = json.dumps(current_nodes, ensure_ascii=False)
        other_data = json.dumps(other_nodes, ensure_ascii=False)
        prompt_template = self.prompts[relation_type]
        return prompt_template.replace("{current}", current_data).replace("{other}", other_data)
        
    def _validate_llm_output(self, output: Any, current_ids: Set[int], other_ids: Set[int]) -> Dict[int, List[int]]:
        """
        严格验证大模型输出格式
        要求：
        1. 键必须是数字或可转换为数字的字符串
        2. 键必须属于current_ids
        3. 值必须是属于other_ids的数字列表
        """
        # print("Validating LLM output:", output)
        # print("Current IDs:", current_ids)
        # print("Other IDs:", other_ids)
        if not isinstance(output, dict):
            raise ValueError("LLM输出必须是字典格式")

        validated = {}
        for str_id, targets in output.items():
            # 验证键是否为有效数字
            try:
                src_id = int(str_id)  # 尝试转换为整数
            except (ValueError, TypeError):
                raise ValueError(f"无效的键类型：'{str_id}'，必须为数字或数字字符串")

            # 验证键是否属于当前批次
            if src_id not in current_ids:
                continue  # 直接跳过不属于当前批次的键

            # 验证值是否为列表
            if not isinstance(targets, list):
                continue  # 跳过非列表类型的值

            # 验证列表中的每个元素
            valid_targets = []
            for t in targets:
                try:
                    if t in other_ids and t != src_id:  # 必须属于other_ids且不等于自身
                        valid_targets.append(t)
                except (ValueError, TypeError):
                    continue  # 跳过无效的目标ID

            if valid_targets:
                validated[src_id] = valid_targets
        # print("Validated output:", validated)
        return validated
    
    def _query_relations_for_batch(self, relation_type: str, current_nodes: List[Dict], other_nodes: List[Dict], retry_count: int = 0) -> Dict[int, List[int]]:
        """
        查询批次节点间的关系
        参数:
            retry_count: 当前重试次数
        """
        if self._shutdown_flag:
            return {}
        #print("HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH")
        # print(current_nodes)
        # print(other_nodes)
        prompt = self._prepare_batch_prompt(relation_type, current_nodes, other_nodes)
        # print(prompt)
        current_ids = {node['All_ID'] for node in current_nodes}
        other_ids = {node['All_ID'] for node in other_nodes}
        
        try:
            logger.debug(f"发送批次提示词给LLM:\n{prompt[:500]}...")
            response = self.llm.invoke(prompt, timeout=30)
            # print(response)
            # 尝试解析JSON（支持从非标准响应中提取）
            try:
                result = parse_json_response(response)
                result = result[0] if isinstance(result, list) else result
                # print(result)
            except json.JSONDecodeError:
                start = response.find('{')
                end = response.rfind('}') + 1
                if start == -1 or end == 0:
                    raise ValueError("响应中未找到有效的JSON数据")
                raw_result = json.loads(response[start:end])
                result = raw_result
            
            # 严格验证输出格式
            try:
                result = self._validate_llm_output(result, current_ids, other_ids)
            except ValueError as e:
                if retry_count < 2:  # 格式错误时自动重试
                    logger.warning(f"输出格式验证失败（{str(e)}），正在重试...")
                    time.sleep(2 ** (retry_count + 1))
                    return self._query_relations_for_batch(relation_type, current_nodes, other_nodes, retry_count + 1)
                raise
            # print("111111111111", result)
            # 确保所有当前节点都有记录（即使没有关系）
            for node in current_nodes:
                if node['All_ID'] not in result.keys():
                    result[node['All_ID']] = []
            print(result)
            return result

        except TimeoutError:
            logger.warning("LLM调用超时")
            if retry_count < 2:  # 最多重试2次
                logger.info(f"正在重试批次处理(尝试 {retry_count + 1})...")
                time.sleep(2 ** (retry_count + 1))  # 指数退避
                return self._query_relations_for_batch(relation_type, current_nodes, other_nodes, retry_count + 1)
            logger.warning("达到最大重试次数，跳过当前批次")
            return {node['All_ID']: [] for node in current_nodes}
        except Exception as e:
            logger.error(f"获取{relation_type}关系时出错: {str(e)}")
            if retry_count < 2:
                logger.info(f"正在重试批次处理(尝试 {retry_count + 1})...")
                time.sleep(2 ** (retry_count + 1))
                return self._query_relations_for_batch(relation_type, current_nodes, other_nodes, retry_count + 1)
            logger.warning("达到最大重试次数，跳过当前批次")
            return {node['All_ID']: [] for node in current_nodes}

    def _print_progress(self, relation_type: str, current_batch_idx: int, other_batch_idx: int):
        """打印当前处理进度"""
        elapsed = time.time() - self._start_time
        progress = (self._processed_count / self._total_batches) * 100 if self._total_batches > 0 else 0
        
        print(f"\r[关系类型: {relation_type}] "
              f"主批次: {current_batch_idx + 1}/{(len(self.all_concept_nodes)-1)//self.current_batch_size + 1} | "
              f"子批次: {other_batch_idx + 1}/{(len(self.all_concept_nodes)-1)//self.other_batch_size + 1} | "
              f"总进度: {progress:.1f}% | "
              f"已处理: {self._processed_count}/{self._total_batches} | "
              f"用时: {elapsed:.1f}s", end="\n", flush=True)

    def _process_relation_type(self, relation_type: str) -> Dict[int, List[int]]:
        """重构版处理器（保持第一段代码的显示风格）"""
        if relation_type in self._completed_relations:
            logger.info(f"关系类型 {relation_type} 已处理完成，跳过")
            return {}

        total_nodes = len(self.all_concept_nodes)
        relation_results = defaultdict(list)
        
        # 动态调整批次大小
        current_batch_size = max(1, min(self.current_batch_size, total_nodes))
        other_batch_size = max(1, min(self.other_batch_size, total_nodes))
        
        # 计算总批次数（用于进度显示）
        total_current_batches = (total_nodes - 1) // current_batch_size + 1
        total_other_batches = (total_nodes - 1) // other_batch_size + 1
        self._global_total = total_current_batches * total_other_batches * len(self.relation_types)
        
        # ============== 外层循环：当前批次节点 ==============
        print(current_batch_size)
        for i in range(self._current_batch_index, total_nodes, current_batch_size):
            if self._shutdown_flag:
                break
                
            batch_key = f"{relation_type}_{i}"
            if batch_key in self._processed_batches:
                logger.debug(f"跳过已处理批次: {batch_key}")
                self._processed_count += ((total_nodes - 1) // other_batch_size + 1)
                continue

            current_batch = self.all_concept_nodes[i:i + current_batch_size]
            self._current_batch_index = i

            # 临时存储当前批次结果
            current_batch_results = defaultdict(list)

            other_nodes = self.all_concept_nodes
            
            # ============== 内层循环：全量节点 ==============
            # 将其他节点分成批次处理
            for j in range(0, len(other_nodes), other_batch_size):
                if self._shutdown_flag:
                    break
                    
                other_batch = other_nodes[j:j + other_batch_size]
                
                # 显示进度
                current_batch_idx = i // current_batch_size
                other_batch_idx = j // other_batch_size
                
                # 获取批次关系（带重试逻辑）
                # print("current: ", current_batch)
                # print("other: ", other_batch)
                batch_result = self._query_relations_for_batch(relation_type, current_batch, other_batch)
                self._processed_count += 1
                self._print_progress(relation_type, current_batch_idx, other_batch_idx)
                
                # 合并结果
                for src_id, targets in batch_result.items():
                    current_batch_results[src_id].extend(targets)
                
                time.sleep(0.1)  # 避免打印过快
            
            # 将当前批次结果合并到总结果
            for src_id, targets in current_batch_results.items():
                relation_results[src_id].extend(targets)
            
            # 标记为已处理
            self._processed_batches.add(batch_key)
            
            # 定期保存检查点
            if (time.time() - (self._last_save_time or 0)) > 300 or len(self._processed_batches) % 10 == 0:
                self._save_checkpoint()
        
        # 最终处理（如果没有中断）
        if not self._shutdown_flag:
            self._completed_relations.add(relation_type)
            print()  # 换行
            
            # 去重并过滤空关系
            final_result = {}
            for src_id, targets in relation_results.items():
                unique_targets = list(set(targets))
                if unique_targets:  # 只保留有实际关系的条目
                    final_result[src_id] = unique_targets
            
            return final_result
        return {}

    def _save_checkpoint(self):
        """保存当前处理状态到检查点文件"""
        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f"checkpoint_{int(time.time())}.pkl"
        )
        
        state = {
            'graph': self.G,
            'processed_batches': self._processed_batches,
            'completed_relations': self._completed_relations,
            'current_batch': self._current_batch_index,
            'all_concept_nodes': self.all_concept_nodes,
            'metadata': {
                'saved_at': time.strftime("%Y-%m-%d %H:%M:%S"),
                'processed': len(self._processed_batches),
                'completed': len(self._completed_relations),
                'processed_count': self._processed_count,
                'total_batches': self._total_batches
            }
        }
        
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(state, f)
        
        # 清理旧检查点（保留最近3个）
        checkpoints = sorted([
            f for f in os.listdir(self.checkpoint_dir) 
            if f.startswith('checkpoint_')
        ], reverse=True)
        
        for old_checkpoint in checkpoints[3:]:
            os.remove(os.path.join(self.checkpoint_dir, old_checkpoint))
            
        self._last_save_time = time.time()
        logger.info(f"\n检查点已保存: {checkpoint_path}")

    def _load_checkpoint(self) -> bool:
        """从最近的检查点恢复状态"""
        try:
            checkpoints = [
                f for f in os.listdir(self.checkpoint_dir) 
                if f.startswith('checkpoint_')
            ]
            if not checkpoints:
                return False
                
            latest_checkpoint = max(checkpoints)  # 获取最新的检查点
            with open(os.path.join(self.checkpoint_dir, latest_checkpoint), 'rb') as f:
                state = pickle.load(f)
            
            self.G = state['graph']
            self._processed_batches = state['processed_batches']
            self._completed_relations = state['completed_relations']
            self._current_batch_index = state['current_batch']
            self.all_concept_nodes = state['all_concept_nodes']
            self._processed_count = state['metadata']['processed_count']
            self._total_batches = state['metadata']['total_batches']
            
            logger.info(f"从检查点恢复: {latest_checkpoint}")
            logger.info(f"已处理批次: {len(self._processed_batches)}")
            logger.info(f"已完成关系: {self._completed_relations}")
            logger.info(f"进度: {self._processed_count}/{self._total_batches}")
            return True
        except Exception as e:
            logger.warning(f"加载检查点失败: {str(e)}")
            return False

    def _ensure_similarity_symmetry_in_relation_maps(self, relation_maps: Dict[str, Dict[str, List[int]]]) -> Dict[str, Dict[str, List[int]]]:
        """
        在relation_maps层面确保相似关系的对称性
        确保键为字符串，值为数字列表的情况下对称性成立
        例如：如果存在 '2': [54,32]，则必须确保 '54' 和 '32' 的键中也包含 2
        """
        if "similar_to" not in relation_maps:
            return relation_maps
        
        # 创建反向映射（注意处理字符串键和数字值的转换）
        reverse_map = defaultdict(list)
        for src_id_str, target_ids in relation_maps["similar_to"].items():
            try:
                src_id = int(src_id_str)  # 将字符串键转为数字用于比较
            except ValueError:
                continue  # 跳过无效的键
                
            for tgt_id in target_ids:
                reverse_map[tgt_id].append(src_id)
        
        # 合并原始关系和反向关系（保持键为字符串）
        for tgt_id, src_ids in reverse_map.items():
            tgt_id_str = str(tgt_id)
            if tgt_id_str not in relation_maps["similar_to"]:
                relation_maps["similar_to"][tgt_id_str] = []
            
            for src_id in src_ids:
                if src_id not in relation_maps["similar_to"][tgt_id_str]:
                    relation_maps["similar_to"][tgt_id_str].append(src_id)
        
        return relation_maps
    
    def _create_edges(self, relation_maps: Dict[str, Dict[int, List[int]]]):
        
        # 1. 先确保相似关系对称
        relation_maps = self._ensure_similarity_symmetry_in_relation_maps(relation_maps)
        # print(relation_maps["similar_to"])
        
        """创建图谱边关系并确保相似关系的对称性"""
        id_to_node = {node['All_ID']: node['NodeName'] for node in self.all_concept_nodes}
        # print(id_to_node)
        edges_added = 0

        max_node_id = max([data['All_ID'] for _, data in self.G.nodes(data=True)], default=0)
        print(max_node_id)
        max_edge_id = max([data.get('All_ID', 0) for _, _, data in self.G.edges(data=True)], default=0)
        print(max_edge_id)
        current_max_id = max(max_node_id, max_edge_id)
        
        # 临时存储相似关系对用于对称性检查
        similarity_pairs = set()
        
        # 处理所有关系类型
        for rel_type, rel_map in relation_maps.items():
            for src_id, target_ids in rel_map.items():
                src_node = id_to_node.get(int(src_id))
                if not src_node:
                    continue
                if(src_node == 454):
                    1
                # 过滤有效目标节点
                valid_targets = [
                    t for t in target_ids 
                    if t in id_to_node and t != src_id
                ]
                
                # 创建边
                for tgt_id in valid_targets:
                    if(tgt_id == 454):
                        1
                    tgt_node = id_to_node[tgt_id]
                    current_max_id += 1
                    self.G.add_edge(
                        tgt_node,
                        src_node,
                        label=rel_type,
                        role='relation',
                        All_ID=current_max_id
                    )
                    edges_added += 1
                    
                    # 记录相似关系对
                    if rel_type == "similar_to":
                        similarity_pairs.add(frozenset({src_id, tgt_id}))
        
        logger.info(f"共添加 {edges_added} 条关系边，最后分配的All_ID为 {current_max_id}")

    def build_relations(self, resume: bool = True) -> nx.MultiDiGraph:
        """
        构建关系图
        参数:
            resume: 是否从检查点恢复
        返回:
            处理后的知识图谱
        """
        # """
        self._total_start_time = time.time()  # 每次运行重置总计时器
        if resume and self._load_checkpoint():
            logger.info("从上次中断处继续处理...")
        else:
            logger.info("开始新的处理任务")
            self._start_time = time.time()

        # 计算全局总批次数
        total_nodes = len(self.all_concept_nodes)
        current_batch_size = max(1, min(self.current_batch_size, total_nodes))
        other_batch_size = max(1, min(self.other_batch_size, total_nodes))
        
        total_current = (total_nodes + current_batch_size - 1) // current_batch_size
        total_other = (total_nodes + other_batch_size - 1) // other_batch_size
        self._global_total = total_current * total_other * len(self.relation_types)
        self._global_processed = 0
        
        # 开始处理
        print(f"\n{'='*50}\n开始处理 {len(self.relation_types)} 种关系类型\n"
              f"总批次数: {self._global_total}\n{'='*50}")
        
        try:
            # 初始化关系结果存储
            relation_maps = {rel_type: {} for rel_type in self.relation_types}
            # print(self._shutdown_flag)
            # 使用线程池并行处理关系类型
            with ThreadPoolExecutor(max_workers=2) as executor:
                # print(self._completed_relations)
                futures = {
                    executor.submit(self._process_relation_type, rel_type): rel_type
                    for rel_type in self.relation_types
                    if rel_type not in self._completed_relations
                }
                
                for future in as_completed(futures):
                    if self._shutdown_flag:
                        executor.shutdown(wait=False, cancel_futures=True)
                        break
                        
                    rel_type = futures[future]
                    # print(rel_type)
                    try:
                        relation_maps[rel_type] = future.result()
                        logger.info(f"\n完成 {rel_type} 关系处理")
                    except Exception as e:
                        logger.error(f"\n处理 {rel_type} 关系时出错: {str(e)}")
                        relation_maps[rel_type] = {}
            
            for i in relation_maps:
                for key in relation_maps[i].keys():
                    relation_maps[i][key] = list(set(relation_maps[i][key]))

            print(relation_maps)
            # print(relation_maps)[0]
            # print(relation_maps)["similar_to"]
            with open('./Graph/Total/Contain.json', 'w') as f:
                json.dump(relation_maps["contains"], f, indent=2)
            with open('./Graph/Total/Similar.json', 'w') as f:
                json.dump(relation_maps["similar_to"], f, indent=2)


            # 创建边关系（所有关系类型处理完成后）
            if not self._shutdown_flag:
                self._create_edges(relation_maps)
                self._save_checkpoint()  # 最终保存
          
        except Exception as e:
            logger.error(f"\n构建过程中断: {str(e)}")
            self._save_checkpoint()
            raise
        
        # """

        """
        # 创建边关系（所有关系类型处理完成后）
        relation_maps = {}
        with open('./Graph/Contain.json', 'r') as f:
            relation_maps["contains"] = json.load(f)
        with open('./Graph/Similar.json', 'r') as f:
            relation_maps["similar_to"] = json.load(f)
        # print(relation_maps)
        if not self._shutdown_flag:
            self._create_edges(relation_maps)
            self._save_checkpoint()  # 最终保存
        """
        print(f"\n{'='*50}\n所有关系处理完成!\n"
              f"总用时: {time.time()-self._start_time:.1f}s\n{'='*50}")

        return self.G

    def clean_checkpoints(self):
        """清理所有检查点文件"""
        for f in os.listdir(self.checkpoint_dir):
            if f.startswith('checkpoint_'):
                os.remove(os.path.join(self.checkpoint_dir, f))
        logger.info("已清理所有检查点文件")

def main():
    # 配置参数
    INPUT_FILE = "./Graph/merged_graph.gml"
    # INPUT_FILE = "./Graph/test.gml"
    OUTPUT_FILE = "./Graph/graph_with_relations_processed.gml"
    
    try:
        # 确保输出目录存在
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        
        # 加载图谱数据（带基础校验）
        G = load_graph(INPUT_FILE)
        if not isinstance(G, nx.MultiDiGraph):
            raise ValueError("加载的图谱格式无效")
        logger.info(f"加载图谱完成，共 {G.number_of_nodes()} 个节点")
        
        # 初始化关系构建器
        builder = NodeRelationBuilder(G)
        
        # 检查点交互逻辑
        if os.listdir(builder.checkpoint_dir):
            print("\n检测到未完成的任务，是否继续？(y/n)")
            if input().strip().lower() == 'y':
                processed_graph = builder.build_relations(resume=True)
            else:
                builder.clean_checkpoints()
                processed_graph = builder.build_relations(resume=False)
        else:
            processed_graph = builder.build_relations(resume=False)
        
        # 保存处理结果
        export_graph(processed_graph, OUTPUT_FILE)
        logger.info(f"处理完成，结果已保存至 {OUTPUT_FILE}")
        
    except KeyboardInterrupt:
        print("\n用户中断处理，已保存检查点")
        sys.exit(0)
    except Exception as e:
        logger.error(f"致命错误: {str(e)}")
        logger.info("建议：")
        logger.info("1. 检查输入文件格式")
        logger.info("2. 查看日志文件定位问题")
        logger.info("3. 修改配置后重新运行")
        sys.exit(1)

if __name__ == "__main__":
    main()