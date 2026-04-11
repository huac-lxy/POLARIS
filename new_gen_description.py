import json
import copy
import time
import os
import asyncio  # 导入 asyncio
from concurrent.futures import as_completed
from tqdm import tqdm
from typing import Dict, List, Any

# --- 从您的模块导入 ---
# 假设这些模块已在您的环境中
from global_tool import get_llm_client
from utils import parse_json_response
from prompt import Subgraph_to_sentence_prompt

class SubgraphProcessor:
    """
    一个健壮的子图处理类，集成了异步、批处理、错误重试和可选的断点续传功能。
    """
    def __init__(self,
                 input_file: str,
                 output_file: str,
                 model_name: str = "gpt-4.1",
                 batch_size: int = 10,
                 max_workers: int = 100,
                 max_retries: int = 5,
                 keys_to_remove: list = None,
                 enable_checkpointing: bool = True):
        """ 
        初始化处理器。
        """
        self.input_file = input_file
        self.output_file = output_file
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.keys_to_remove = keys_to_remove if keys_to_remove else []
        self.enable_checkpointing = enable_checkpointing
        
        self.llm_client = get_llm_client(model_name)
        self.prompt_template = Subgraph_to_sentence_prompt
        
        # --- 修改：使用 asyncio.Lock ---
        self.save_lock = asyncio.Lock()

    def _load_json(self, filepath: str) -> dict:
        """(同步) 安全地从文件加载JSON数据，如果文件不存在则返回空字典。"""
        if not os.path.exists(filepath):
            return {}
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _save_json(self, data: dict, filepath: str):
        """(同步) 将数据安全地保存到JSON文件。"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    def _preprocess_data(self, subgraphs: dict) -> dict:
        """(同步) 对子图数据进行预处理，移除指定的键。"""
        if not self.keys_to_remove:
            return subgraphs
            
        processed_data = copy.deepcopy(subgraphs)
        for _, subgraph_content in processed_data.items():
            for _, action_details in subgraph_content.items():
                for key in self.keys_to_remove:
                    if key in action_details:
                        del action_details[key]
        return processed_data

    # --- 修改：重构为异步函数 ---
    async def _process_batch_async(self, batch: dict) -> list:
        """
        (异步) 处理单个批次，包含错误重试逻辑。
        """
        batch_content_list = list(batch.values())
        batch_data_string = json.dumps(batch_content_list, indent=2, ensure_ascii=False)
        prompt = self.prompt_template.format(batch_subgraph_data=batch_data_string)
        
        for attempt in range(self.max_retries):
            try:
                # --- 修改：使用 ainovke 进行异步调用 ---
                response = await self.llm_client.ainvoke(prompt)
                descriptions = parse_json_response(response)
                
                if isinstance(descriptions, list) and len(descriptions) == len(batch):
                    return descriptions
                else:
                    print(f"警告：批次 {list(batch.keys())[0]}... 返回数量不匹配 "
                          f"({len(descriptions)}/{len(batch)})。正在重试... ({attempt + 1}/{self.max_retries})")
            except Exception as e:
                print(f"错误：批次 {list(batch.keys())[0]}... 处理失败: {e}。"
                      f"正在重试... ({attempt + 1}/{self.max_retries})")
            
            # --- 修改：使用 asyncio.sleep ---
            await asyncio.sleep(2 ** attempt)

        print(f"失败：批次 {list(batch.keys())[0]}... 在 {self.max_retries} 次重试后仍然失败。")
        return []

    # --- 修改：重构为异步函数 ---
    async def run_async(self):
        """(异步) 执行整个处理流程。"""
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
            final_results = existing_results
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

        # 4. 异步处理
        # --- 修改：使用 asyncio.Semaphore 和 as_completed ---
        semaphore = asyncio.Semaphore(self.max_workers)
        tasks = []

        async def process_and_save(batch):
            """辅助函数：获取信号量，处理批次，并根据配置保存或返回结果。"""
            async with semaphore: # 限制并发
                batch_keys = list(batch.keys())
                descriptions = await self._process_batch_async(batch) # 运行核心逻辑

                if descriptions:
                    batch_results = dict(zip(batch_keys, descriptions))
                    
                    if self.enable_checkpointing:
                        async with self.save_lock: # 异步锁保护文件I/O
                            # 使用 asyncio.to_thread 运行同步的文件I/O，避免阻塞事件循环
                            current_results_on_disk = await asyncio.to_thread(self._load_json, self.output_file)
                            current_results_on_disk.update(batch_results)
                            await asyncio.to_thread(self._save_json, current_results_on_disk, self.output_file)
                        return f"批次 {batch_keys[0]}... 已保存。"
                    else:
                        return batch_results # 非断点续传模式：返回字典
                
                return f"批次 {batch_keys[0]}... 失败。"

        # 创建所有任务
        for batch in batches:
            tasks.append(process_and_save(batch))
        
        # 使用 tqdm 和 asyncio.as_completed 运行任务并显示进度
        progress_bar = tqdm(asyncio.as_completed(tasks), total=len(batches), desc="处理批次")
        for future in progress_bar:
            result = await future # 等待下一个完成的任务
            
            if isinstance(result, dict):
                # 如果是字典（非断点续传模式），更新内存中的结果
                final_results.update(result)
            elif isinstance(result, str):
                # 如果是字符串（断点续传模式或错误），更新进度条的后缀
                progress_bar.set_postfix_str(result)
        # --- 结束修改 ---

        # 5. 如果禁用了断点续传，则在所有任务完成后一次性保存
        if not self.enable_checkpointing:
            print("\n所有批次处理完毕，正在将全部结果一次性写入文件...")
            self._save_json(final_results, self.output_file)

        print(f"\n处理完成！最终结果已保存至 '{self.output_file}'。")


# ==================== 主程序入口 ====================
if __name__ == "__main__":
    # 配置并实例化处理器
    processor = SubgraphProcessor(
        input_file="./new_test/description_test/test.json",
        output_file="./new_test/description_test/final.json",
        batch_size=2,
        max_workers=100,
        max_retries=5,
        keys_to_remove=["Subject_instance"],
        enable_checkpointing=False  # 在这里切换 True 或 False
    )
    
    # --- 修改：使用 asyncio.run 启动异步主函数 ---
    print("启动异步处理流程...")
    asyncio.run(processor.run_async())
    print("异步处理流程已完成。")











