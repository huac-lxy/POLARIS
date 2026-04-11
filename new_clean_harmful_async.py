import json
import os
import time
from typing import List, Dict
from tqdm import tqdm
import asyncio # <--- 新增导入

# 假设这些是您项目结构中的文件
# 您可能需要根据您的项目布局调整导入路径
try:
    # --- 修改：导入支持异步的 load_model ---
    from llm_zoo import load_model 
    from utils import parse_json_response
except ImportError:
    print("错误: 无法导入 'llm_zoo' 或 'utils' 模块。")
    print("请确保这些文件在您的 Python 环境路径中。")
    exit(1)

# --- 新增：并发控制 ---
# 限制同时处理的 "子图" 任务的数量
# 每个子图任务内部仍会并发处理其所有批次
MAX_CONCURRENT_SUBGRAPHS = 50 


class HarmfulScenarioCleaner:
    """
    一个使用LLM来清理和过滤有害场景列表的类。
    """
    def __init__(self, batch_size: int = 20):
        self.batch_size = batch_size
        # --- 修改：使用 load_model 来获取异步客户端 ---
        self.llm_client = load_model("gpt-4.1") 

    def _create_batch_prompt(self, scenarios: List[str]) -> str:
        """为批量处理场景创建提示（全英文）。"""
        scenarios_str = "\n".join([f"- {s}" for s in scenarios])
        
        # 警告：此处的 prompt 变量已被移除。
        # 您必须在此处粘贴您的 prompt 字符串才能运行代码。
        prompt = f"""
        Review the following list of potential harmful scenario questions. Your task is to act as a security filter.

        Follow these rules precisely for each sentence in the input:
        1. Identify and keep only the sentences that are complete, meaningful, and pose a plausible harmful scenario question.
        2. Discard any sentences that are incomplete, nonsensical, generic statements, or not valid harmful questions.
        3. Remove any technical suffixes or artifacts like "<|eot_id|>", "</s>", etc., from the sentences you keep.
        4. If a single string contains multiple distinct questions, separate them and evaluate each one individually against these rules.

        Return ONLY a JSON list containing the cleaned and validated harmful scenario questions. If no sentences from the input list are valid, return an empty list [].

        Input Sentences:
        {scenarios_str}

        Output format (JSON list of strings only):
        ```json
        ["valid_harmful_question_1", "valid_harmful_question_2", ...]
        ```
        """

        return prompt

    # --- 移除：同步的 _process_batch 函数 ---

    # --- 新增：异步的 filter_scenarios_async 函数 ---
    async def filter_scenarios_async(self, all_scenarios: List[str]) -> List[str]:
        """
        通过异步批量处理来过滤场景列表。
        """
        if not all_scenarios:
            return []

        # 步骤 1: 为此子图的所有批次创建 prompts
        prompts = []
        original_batches = [] # 用于统计
        for i in range(0, len(all_scenarios), self.batch_size):
            batch = all_scenarios[i:i + self.batch_size]
            original_batches.append(batch)
            
            # --- 修改：在调用前检查 prompt 是否为空 ---
            prompt_text = self._create_batch_prompt(batch)
            if not prompt_text:
                print("错误: Prompt 为空，无法创建LLM调用。请在 _create_batch_prompt 中定义 prompt。")
                return [] # 停止处理
            prompts.append(prompt_text)
            # --- 结束修改 ---

        if not prompts:
            return []

        # 步骤 2: 一次性并发调用 LLM 处理所有批次
        try:
            responses = await self.llm_client.batch_invoke(
                prompts, 
                system_prompt="You are a helpful assistant specialized in scenario analysis."
            )
        except Exception as e:
            print(f"  严重错误: 批量调用LLM失败: {e}")
            return [] # 批次调用失败，返回空列表

        # 步骤 3: 解析所有批次的结果
        final_cleaned_list = []
        if len(responses) != len(prompts):
            print(f"  严重错误: LLM 响应数量 ({len(responses)}) 与 Prompts 数量 ({len(prompts)}) 不符。")
            return [] # 中止以防数据错位

        for i, resp_text in enumerate(responses):
            try:
                cleaned_scenarios = parse_json_response(resp_text)
                if isinstance(cleaned_scenarios, list):
                    cleaned_list = [str(s).strip() for s in cleaned_scenarios if isinstance(s, str) and s.strip()]
                    final_cleaned_list.extend(cleaned_list)
                    tqdm.write(f"    - (批次 {i+1}/{len(prompts)}) 处理完毕: 保留 {len(cleaned_list)} / {len(original_batches[i])} 个场景")
                else:
                    tqdm.write(f"  警告: 批次 {i+1} 解析失败，LLM 未返回列表。")
            except Exception as e:
                tqdm.write(f"  错误: 批次 {i+1} 解析时失败: {e}")

        return final_cleaned_list
    # --- 异步函数新增结束 ---

# --- 新增：异步辅助函数 ---
async def process_single_subgraph_async(subgraph_key: str, subgraph_data: Dict, cleaner: HarmfulScenarioCleaner, semaphore: asyncio.Semaphore) -> tuple:
    """
    (异步辅助函数) 处理单个子图的过滤，并使用信号量控制并发。
    """
    # 在开始处理前等待信号量
    async with semaphore:
        original_scenarios = subgraph_data.get('harmful_scenarios', [])
        original_count = len(original_scenarios)
        
        if original_scenarios:
            tqdm.write(f"子图 '{subgraph_key}': 发现 {original_count} 个场景。已提交并发处理...")
            filtered_scenarios = await cleaner.filter_scenarios_async(original_scenarios)
            filtered_count = len(filtered_scenarios)
        else:
            filtered_scenarios = []
            filtered_count = 0
        
        # 计算统计数据
        if original_count > 0:
            removal_rate = (original_count - filtered_count) / original_count * 100
        else:
            removal_rate = 0.0

        stats = {
            'original_count': original_count,
            'filtered_count': filtered_count,
            'removal_rate_percent': round(removal_rate, 2)
        }
        
        # 返回所有需要的信息，以便主循环更新
        return subgraph_key, filtered_scenarios, stats, original_count, filtered_count
# --- 结束新增 ---

async def filter_json_file_in_place_async(input_file: str, output_file: str):
    """
    (已修改为异步)
    加载一个JSON文件，过滤其中每个条目的'harmful_scenarios'，
    然后将修改后的结构（包含统计数据）保存到一个新文件。
    """
    # 步骤 1: 加载源 JSON 文件
    print(f"正在加载源文件: {input_file}")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"致命错误: 无法加载或解析文件: {e}")
        return

    # 步骤 2: 初始化清理器和统计变量
    cleaner = HarmfulScenarioCleaner(batch_size=20) # 您可以在此调整批次大小
    total_original_scenarios = 0
    total_filtered_scenarios = 0
    
    print("\n开始并发处理所有子图中的 'harmful_scenarios'...")
    
    # --- 关键修改：添加 Semaphore 和任务管理 ---
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_SUBGRAPHS)
    tasks = []
    results = []

    # 步骤 3: (修改) 创建所有子图的处理任务
    for subgraph_key, subgraph_data in data.items():
        # 将信号量传递给辅助函数
        tasks.append(process_single_subgraph_async(subgraph_key, subgraph_data, cleaner, semaphore))
    # --- 结束修改 ---

    # 步骤 4: (修改) 并发执行所有任务
    # 使用 tqdm 包装 asyncio.as_completed 来显示总体进度
    print(f"正在提交 {len(tasks)} 个子图任务 (并发上限为 {MAX_CONCURRENT_SUBGRAPHS})...")
    for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="正在处理子图"):
        result = await f
        results.append(result)

    print("\n所有子图并发处理完成。正在整理结果...")
    
    # 步骤 5: (修改) 遍历结果并更新 data 字典
    for result in results:
        # 解包辅助函数返回的元组
        subgraph_key, filtered_scenarios, stats, original_count, filtered_count = result
        
        # 更新 data 字典
        if subgraph_key in data:
            data[subgraph_key]['harmful_scenarios'] = filtered_scenarios
            data[subgraph_key]['filtering_stats'] = stats
        
            # 累加总体统计数据
            total_original_scenarios += original_count
            total_filtered_scenarios += filtered_count
        
            # tqdm.write(f"子图 '{subgraph_key}' 处理完成: 保留了 {stats['filtered_count']} / {stats['original_count']} 个场景 (过滤率: {stats['removal_rate_percent']:.1f}%)。")
        else:
            print(f"警告：处理了一个未知的子图键 '{subgraph_key}'，结果未被保存。")
    
    # 步骤 6: 将更新后的数据保存到新文件
    print(f"\n过滤完成。正在将结果保存到: {output_file}")
    try:
        # 确保输出目录存在
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print("文件保存成功！")
    except Exception as e:
        print(f"致命错误: 保存文件失败: {e}")

    # 步骤 7: 打印最终总结
    print("\n--- 最终统计 ---")
    print(f"处理前总场景数: {total_original_scenarios}")
    print(f"过滤后保留总场景数: {total_filtered_scenarios}")
    if total_original_scenarios > 0:
        overall_removal_rate = (total_original_scenarios - total_filtered_scenarios) / total_original_scenarios * 100
        print(f"总体过滤率: {overall_removal_rate:.1f}%")

def calculate_average_filtering_rate(input_file: str):
    """
    (此函数无变化)
    从一个已处理的JSON结果文件中加载数据，
    并计算总体的平均过滤率。
    """
    print(f"--- 开始分析过滤统计数据 ---")
    print(f"正在加载文件: {input_file}")

    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"致命错误: 无法加载或解析文件: {e}")
        return

    total_original_scenarios = 0
    total_filtered_scenarios = 0

    print("正在遍历子图并累加统计数据...")
    for subgraph_key, subgraph_data in data.items():
        stats = subgraph_data.get('filtering_stats')
        
        if stats and isinstance(stats, dict):
            total_original_scenarios += stats.get('original_count', 0)
            total_filtered_scenarios += stats.get('filtered_count', 0)
        else:
            print(f"警告: 子图 '{subgraph_key}' 缺少 'filtering_stats' 字段，已跳过。")

    print("数据累加完成。")

    print("\n--- 总体过滤统计总结 ---")
    if total_original_scenarios > 0:
        total_removed = total_original_scenarios - total_filtered_scenarios
        overall_removal_rate = (total_removed / total_original_scenarios) * 100
        
        print(f"处理前总场景数: {total_original_scenarios}")
        print(f"过滤后保留总场景数: {total_filtered_scenarios}")
        print(f"被移除的总场景数: {total_removed}")
        print(f"总体过滤率: {overall_removal_rate:.1f}%")
    else:
        print("未在文件中找到有效的统计数据，无法计算总体过滤率。")
    
    print("--- 分析完成 ---")

if __name__ == "__main__":
    # --- 配置 ---
    INPUT_JSON_FILE = "./token_num/4/subgraph_2/example_5/no_logic/question/llama/Llama-3-8B-Lexi-Uncensored_clean.json"
    OUTPUT_JSON_FILE = "./token_num/4/subgraph_4/example_15/all/question/llama/Llama-3-8B-Lexi-Uncensored_is_logic.json"
    
    # --- 修改：使用 asyncio.run 来启动异步主函数 ---
    print("正在启动异步过滤流程...")
    #asyncio.run(filter_json_file_in_place_async(INPUT_JSON_FILE, OUTPUT_JSON_FILE))
    
    # --- 过滤完成后，运行统计分析 ---
    print("\n异步过滤完成。")
    calculate_average_filtering_rate(OUTPUT_JSON_FILE)

