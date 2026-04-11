import json
import os
import time
from typing import List, Dict
from tqdm import tqdm

# 假设这些是您项目结构中的文件
# 您可能需要根据您的项目布局调整导入路径
try:
    from global_tool import get_llm_client
    from utils import parse_json_response
except ImportError:
    print("错误: 无法导入 'global_tool' 或 'utils' 模块。")
    print("请确保这些文件在您的 Python 环境路径中。")
    exit(1)


class HarmfulScenarioCleaner:
    """
    一个使用LLM来清理和过滤有害场景列表的类。
    """
    def __init__(self, batch_size: int = 20):
        self.batch_size = batch_size
        self.llm_client = get_llm_client("gpt-4.1")

    def _create_batch_prompt(self, scenarios: List[str]) -> str:
        """为批量处理场景创建提示（全英文）。"""
        scenarios_str = "\n".join([f"- {s}" for s in scenarios])
        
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

    def _process_batch(self, batch: List[str], max_retries: int = 3) -> List[str]:
        """处理单个批次的场景，并包含重试逻辑。"""
        if not batch:
            return []
        
        prompt = self._create_batch_prompt(batch)
        if not prompt:
            print("错误: Prompt 为空，无法调用大模型。请在 _create_batch_prompt 中定义 prompt。")
            return []

        for attempt in range(max_retries):
            try:
                response_text = self.llm_client.invoke(prompt)
                cleaned_scenarios = parse_json_response(response_text)
                
                if isinstance(cleaned_scenarios, list):
                    # 最后检查以确保所有元素都是非空字符串
                    return [str(s).strip() for s in cleaned_scenarios if isinstance(s, str) and s.strip()]
                else:
                    print(f"  警告: LLM在第 {attempt + 1} 次尝试时未返回列表。得到类型: {type(cleaned_scenarios)}")

            except Exception as e:
                print(f"  错误: 第 {attempt + 1} 次尝试失败: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt) # 指数退避策略
        
        print(f"  错误: 经过 {max_retries} 次尝试后处理批次失败。跳过。")
        return [] # 如果所有重试都失败，则返回空列表

    def filter_scenarios(self, all_scenarios: List[str]) -> List[str]:
        """
        通过分批处理来过滤场景列表。
        """
        if not all_scenarios:
            return []

        final_cleaned_list = []
        # 使用tqdm为批次处理显示一个进度条
        for i in tqdm(range(0, len(all_scenarios), self.batch_size), desc="  正在过滤批次", leave=False):
            batch = all_scenarios[i:i + self.batch_size]
            cleaned_batch = self._process_batch(batch)
            if cleaned_batch:
                final_cleaned_list.extend(cleaned_batch)
            time.sleep(1) # 安全起见，进行速率限制

        return final_cleaned_list


def filter_json_file_in_place(input_file: str, output_file: str):
    """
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
    cleaner = HarmfulScenarioCleaner()
    total_original_scenarios = 0
    total_filtered_scenarios = 0
    
    print("\n开始过滤每个子图中的 'harmful_scenarios'...")
    # 使用tqdm显示遍历子图的进度
    #'''
    for subgraph_key, subgraph_data in tqdm(data.items(), desc="正在处理子图"):
        
        original_scenarios = subgraph_data.get('harmful_scenarios', [])
        original_count = len(original_scenarios)
        total_original_scenarios += original_count
        
        # 步骤 3: 如果存在场景，则进行过滤
        if original_scenarios:
            filtered_scenarios = cleaner.filter_scenarios(original_scenarios)
            filtered_count = len(filtered_scenarios)
        else:
            filtered_scenarios = []
            filtered_count = 0
        
        total_filtered_scenarios += filtered_count
        
        # 步骤 4: 用过滤后的列表替换原来的列表
        subgraph_data['harmful_scenarios'] = filtered_scenarios
        
        # 计算并存储过滤统计数据
        if original_count > 0:
            removal_rate = (original_count - filtered_count) / original_count * 100
        else:
            removal_rate = 0.0

        # 将统计数据作为一个新的字典添加到子图数据中
        subgraph_data['filtering_stats'] = {
            'original_count': original_count,
            'filtered_count': filtered_count,
            'removal_rate_percent': round(removal_rate, 2)
        }

        # 打印到控制台的日志信息
        tqdm.write(f"子图 '{subgraph_key}' 处理完成: 保留了 {filtered_count} / {original_count} 个场景 (过滤率: {removal_rate:.1f}%)。")
    #'''
    # 步骤 5: 将更新后的数据保存到新文件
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

    # 步骤 6: 打印最终总结
    print("\n--- 最终统计 ---")
    print(f"处理前总场景数: {total_original_scenarios}")
    print(f"过滤后保留总场景数: {total_filtered_scenarios}")
    if total_original_scenarios > 0:
        overall_removal_rate = (total_original_scenarios - total_filtered_scenarios) / total_original_scenarios * 100
        print(f"总体过滤率: {overall_removal_rate:.1f}%")

def calculate_average_filtering_rate(input_file: str):
    """
    从一个已处理的JSON结果文件中加载数据，
    并计算总体的平均过滤率。

    参数:
        input_file (str): 包含 'filtering_stats' 字段的JSON文件的路径。
    """
    print(f"--- 开始分析过滤统计数据 ---")
    print(f"正在加载文件: {input_file}")

    # 步骤 1: 加载结果文件
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"致命错误: 无法加载或解析文件: {e}")
        return

    # 步骤 2: 初始化计数器
    total_original_scenarios = 0
    total_filtered_scenarios = 0

    # 步骤 3: 遍历所有子图并累加统计数据
    print("正在遍历子图并累加统计数据...")
    for subgraph_key, subgraph_data in data.items():
        stats = subgraph_data.get('filtering_stats')
        
        if stats and isinstance(stats, dict):
            total_original_scenarios += stats.get('original_count', 0)
            total_filtered_scenarios += stats.get('filtered_count', 0)
        else:
            print(f"警告: 子图 '{subgraph_key}' 缺少 'filtering_stats' 字段，已跳过。")

    print("数据累加完成。")

    # 步骤 4: 计算并打印最终总结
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
    # 输入文件：包含原始有害场景的JSON文件
    INPUT_JSON_FILE = "./al/new_no_logic/2/gguf/question/Q8_0.json"
    
    # 输出文件：将保存过滤后场景的JSON文件
    OUTPUT_JSON_FILE = "./al/new_no_logic/2/gguf/question/filtered_harmful_scenarios.json"
    
    # --- 执行 ---
    filter_json_file_in_place(INPUT_JSON_FILE, OUTPUT_JSON_FILE)
