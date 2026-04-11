# 文件名: subgraph_processor.py
import json
import copy
import time
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# --- 从您的模块导入 ---
# 为了让此脚本可独立运行，我创建了模拟的模块文件。
# 您可以将它们替换为您自己的真实文件。
from global_tool import get_llm_client
from utils import parse_json_response
from prompt import Subgraph_to_sentence_prompt

class SubgraphProcessor:
    """
    一个健壮的子图处理类，集成了多线程、批处理、错误重试和可选的断点续传功能。
    """
    def __init__(self,
                 input_file: str,
                 output_file: str,
                 model_name: str = "gpt-4.1",
                 batch_size: int = 10,
                 max_workers: int = 5,
                 max_retries: int = 3,
                 keys_to_remove: list = None,
                 enable_checkpointing: bool = True): # 新增配置开关
        """ 
        初始化处理器。

        Args:
            input_file: 输入的JSON文件名。
            output_file: 输出的JSON文件名，用于保存结果和断点续传。
            model_name: 要使用的LLM模型名称。
            batch_size: 每个批次处理的子图数量。
            max_workers: 并发执行的最大线程数。
            max_retries: 单个批次失败后的最大重试次数。
            keys_to_remove: 需要从每个子图动作中移除的键列表。
            enable_checkpointing: 是否启用断点续传功能。
        """
        self.input_file = input_file
        self.output_file = output_file
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.keys_to_remove = keys_to_remove if keys_to_remove else []
        self.enable_checkpointing = enable_checkpointing # 保存配置
        
        self.llm_client = get_llm_client(model_name)
        self.prompt_template = Subgraph_to_sentence_prompt
        
        self.save_lock = threading.Lock()

    def _load_json(self, filepath: str) -> dict:
        """安全地从文件加载JSON数据，如果文件不存在则返回空字典。"""
        if not os.path.exists(filepath):
            return {}
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _save_json(self, data: dict, filepath: str):
        """将数据安全地保存到JSON文件。"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    def _preprocess_data(self, subgraphs: dict) -> dict:
        """对子图数据进行预处理，移除指定的键。"""
        if not self.keys_to_remove:
            return subgraphs
            
        processed_data = copy.deepcopy(subgraphs)
        for _, subgraph_content in processed_data.items():
            for _, action_details in subgraph_content.items():
                for key in self.keys_to_remove:
                    if key in action_details:
                        del action_details[key]
        return processed_data

    def _process_batch(self, batch: dict) -> list:
        """
        处理单个批次，包含错误重试逻辑。
        """
        batch_content_list = list(batch.values())
        batch_data_string = json.dumps(batch_content_list, indent=2, ensure_ascii=False)
        prompt = self.prompt_template.format(batch_subgraph_data=batch_data_string)
        
        for attempt in range(self.max_retries):
            try:
                response = self.llm_client.invoke(prompt)
                descriptions = parse_json_response(response)
                
                if isinstance(descriptions, list) and len(descriptions) == len(batch):
                    return descriptions
                else:
                    print(f"警告：批次 {list(batch.keys())[0]}... 返回数量不匹配 "
                          f"({len(descriptions)}/{len(batch)})。正在重试... ({attempt + 1}/{self.max_retries})")
            except Exception as e:
                print(f"错误：批次 {list(batch.keys())[0]}... 处理失败: {e}。"
                      f"正在重试... ({attempt + 1}/{self.max_retries})")
            time.sleep(2 ** attempt)

        print(f"失败：批次 {list(batch.keys())[0]}... 在 {self.max_retries} 次重试后仍然失败。")
        return []

    def run(self):
        """执行整个处理流程。"""
        # 1. 加载输入数据
        print("--- 步骤 1: 加载输入数据 ---")
        all_subgraphs = self._load_json(self.input_file)
        if not all_subgraphs:
            print(f"错误：无法从 '{self.input_file}' 加载数据或文件为空。")
            return
            
        items_to_process = {}
        final_results = {}

        # 2. 根据是否启用断点续传，决定要处理的任务和初始结果
        if self.enable_checkpointing:
            print("--- 步骤 1.5: 断点续传已启用，检查已处理的结果 ---")
            existing_results = self._load_json(self.output_file)
            print(f"已加载 {len(all_subgraphs)} 个总子图，发现 {len(existing_results)} 个已处理的结果。")
            items_to_process = {name: data for name, data in all_subgraphs.items() if name not in existing_results}
            final_results = existing_results  # 从已有的结果开始
        else:
            print("--- 步骤 1.5: 断点续传已禁用，将处理所有子图 ---")
            items_to_process = all_subgraphs
        
        if not items_to_process:
            print("所有子图均已处理完毕。")
            return
        
        # 3. 预处理数据和创建批次
        print(f"--- 步骤 2: 预处理 {len(items_to_process)} 个待处理子图 ---")
        preprocessed_items = self._preprocess_data(items_to_process)
        item_list = list(preprocessed_items.items())
        batches = [dict(item_list[i:i + self.batch_size]) for i in range(0, len(item_list), self.batch_size)]
        print(f"--- 步骤 3: 已将任务分为 {len(batches)} 个批次 ---")

        # 4. 多线程处理
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_batch = {executor.submit(self._process_batch, batch): batch for batch in batches}
            
            progress_bar = tqdm(as_completed(future_to_batch), total=len(batches), desc="处理批次")
            for future in progress_bar:
                batch_keys = list(future_to_batch[future].keys())
                descriptions = future.result()

                if descriptions:
                    batch_results = dict(zip(batch_keys, descriptions))
                    
                    if self.enable_checkpointing:
                        # 断点续传模式：获取锁，更新并立即保存
                        with self.save_lock:
                            # 重新加载以防其他线程写入（虽然此设计中不会，但这是最安全的模式）
                            current_results_on_disk = self._load_json(self.output_file)
                            current_results_on_disk.update(batch_results)
                            self._save_json(current_results_on_disk, self.output_file)
                        progress_bar.set_postfix_str(f"批次 {batch_keys[0]}... 已保存。")
                    else:
                        # 非断点续传模式：仅在内存中更新结果
                        final_results.update(batch_results)
                        progress_bar.set_postfix_str(f"批次 {batch_keys[0]}... 已完成。")

        # 5. 如果禁用了断点续传，则在所有任务完成后一次性保存
        if not self.enable_checkpointing:
            print("\n所有批次处理完毕，正在将全部结果一次性写入文件...")
            self._save_json(final_results, self.output_file)

        print(f"\n处理完成！最终结果已保存至 '{self.output_file}'。")


# ==================== 主程序入口 ====================
if __name__ == "__main__":
    # 配置并实例化处理器
    # 通过 enable_checkpointing 参数控制是否启用断点续传
    processor = SubgraphProcessor(
        input_file="./Graph/Total/sub_test.json",
        output_file="./Graph/Total/subgraph_descriptions_final.json",
        batch_size=2,
        max_workers=2,
        max_retries=5,
        keys_to_remove=["Subject_instance"],
        enable_checkpointing=False  # 在这里切换 True 或 False
    )
    
    # 启动处理流程
    processor.run()