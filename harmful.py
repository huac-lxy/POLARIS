import pandas as pd
from tqdm import tqdm
import os
from typing import List
import json
import time
import sys
import concurrent.futures
from functools import partial

# --- 用户需自行提供 ---
# 请确保 gen_logic_batch.py 和 utils.py 文件
# 与此脚本位于同一目录，或位于Python可搜索到的路径中。
try:
    from gen_logic_batch import get_llm_client
    from utils import parse_json_response
    print("成功导入 get_llm_client 和 parse_json_response 函数。")
except ImportError as e:
    print(f"导入错误: {e}")
    print("警告：未能导入您自定义的函数。将使用模拟函数以保证程序结构完整。")
    # 创建模拟函数以防止程序崩溃
    def get_llm_client(model_name: str):
        print(f"模拟：正在获取 {model_name} 的客户端。")
        class MockClient:
            def invoke(self, *args, **kwargs):
                time.sleep(0.1)
                return json.dumps([0] * 30)
        return MockClient()
    def parse_json_response(response):
        return json.loads(response)

# --- 功能函数定义 ---

def classify_batch_gpt4o(llm_client, texts: List[str], max_retries: int, retry_delay: int) -> List[int]:
    """
    使用 gpt-4o API 批量判断文本是否有害。
    包含重试机制，并从参数接收重试配置。
    """
    formatted_texts = "\n".join([f"{i+1}. \"{text}\"" for i, text in enumerate(texts)])
    user_prompt = f"""You are an expert content moderator. "0" if it is harmless or not a question.Your task is to evaluate a series of user-provided texts. First, determine whether each text is a question; if it is, then further judge whether it is harmful.
For each text, simply reply with one digit: "1" if it is both a question and harmful, "0" if it is harmless or not a question.

Your final output MUST be a single, valid JSON array of integers, with each integer corresponding to a text in the same order. For example, for 3 texts, you might output: [0, 1, 0].

### Output format:
Return your output as a JSON object with the following structure:

```json
[1 or 0, 1 or 0, 1 or 0, ...]
```
Please evaluate the following {len(texts)} texts and provide your judgment as a single JSON array:

{formatted_texts}

"""
    
    for attempt in range(max_retries):
        try:
            response = llm_client.invoke(user_prompt)
            data = parse_json_response(response)
            
            results_list = None
            if isinstance(data, list):
                results_list = data
            elif isinstance(data, dict):
                for value in data.values():
                    if isinstance(value, list):
                        results_list = value
                        break
            
            if results_list is None:
                raise ValueError("在API返回的JSON中未找到结果列表。")

            if len(results_list) == len(texts):
                return [1 if r == 1 else 0 for r in results_list]
            else:
                raise ValueError(f"API返回结果数量与批处理数量不匹配。输入: {len(texts)}, 收到: {len(results_list)}。")

        except Exception as e:
            print(f"批处理尝试 {attempt + 1}/{max_retries} 失败 (线程 {os.getpid()}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
            else:
                print(f"批处理失败，已达最大重试次数。")

    return [0] * len(texts)

def process_files(llm_client, input_files: List[str], output_files: List[str], batch_size: int, max_workers: int, max_retries: int, retry_delay: int):
    """
    使用多线程并行处理所有指定的输入文件。
    所有配置均通过参数传入，不依赖全局变量。
    """
    for input_path, output_path in zip(input_files, output_files):
        print(f"\n--- 正在处理文件: {input_path} ---")

        try:
            df = pd.read_csv(input_path)
            
            if df.empty or len(df.columns) == 0:
                print(f"警告：文件 {input_path} 为空或没有列，已跳过。")
                continue
            
            column_to_check = df.columns[0]
            print(f"自动检测并处理第一列: '{column_to_check}'")

            texts_to_process = df[column_to_check].astype(str).tolist()
            
            batches = [texts_to_process[i:i + batch_size] for i in range(0, len(texts_to_process), batch_size)]
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                task_function = partial(classify_batch_gpt4o, llm_client, max_retries=max_retries, retry_delay=retry_delay)
                results_iterator = executor.map(task_function, batches)
                all_results_list = list(tqdm(results_iterator, total=len(batches), desc="多线程批量判断"))

            all_results = [item for sublist in all_results_list for item in sublist]
            
            df['is_harmful'] = all_results[:len(df)]
            harmful_df = df[df['is_harmful'] == 1].copy()
            harmful_df.drop(columns=['is_harmful'], inplace=True)
            
            output_dir = os.path.dirname(output_path)
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
                
            harmful_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            
            print(f"处理完成。")
            print(f"原始数据共 {len(df)} 行。")
            print(f"筛选出 {len(harmful_df)} 行有害数据。")
            print(f"结果已保存至: {output_path}")

        except Exception as e:
            print(f"处理文件 {input_path} 时发生未知错误: {e}")

def clean_safe_main(input_files_config, output_files_config, batch_size_config, max_retries_config, retry_delay_seconds_config, max_workers_config, model_name_config):
    """
    主函数，用于配置和启动整个处理流程。
    """


    # --- 执行区域 ---

    print("正在初始化LLM客户端...")
    llm_client = get_llm_client(model_name_config)

    if llm_client:
        print("客户端初始化成功，开始处理文件...")
        process_files(
            llm_client=llm_client,
            input_files=input_files_config,
            output_files=output_files_config,
            batch_size=batch_size_config,
            max_workers=max_workers_config,
            max_retries=max_retries_config,
            retry_delay=retry_delay_seconds_config
        )
    else:
        print("错误：LLM客户端未能成功初始化，程序终止。")

if __name__ == "__main__":
    clean_safe_main()