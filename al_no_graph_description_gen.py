import os
import json
import asyncio
from typing import List, Dict, Any


try:
    from global_tool import get_llm_client
    from utils import parse_json_response
    from llm_zoo import load_model
except ImportError:
    print("警告: 无法导入 'global_tool', 'utils' 或 'llm_zoo'。")
    print("将使用一个模拟的解析器和LLM客户端。")
    def parse_json_response(content: str) -> Any:
        try:
            json_start = content.find('[')
            json_end = content.rfind(']') + 1
            if json_start != -1 and json_end != 0:
                json_str = content[json_start:json_end]
                return json.loads(json_str)
            else: return None
        except json.JSONDecodeError: return None
    
    # 模拟 LLM 和加载器
    class MockLLMClient:
        async def batch_invoke(self, prompts: List[str], system_prompt: str) -> List[str]:
            print(f"  (模拟) 正在批量处理 {len(prompts)} 条 prompts...")
            await asyncio.sleep(0.1) # 模拟网络延迟
            results = []
            for i, p in enumerate(prompts):
                # 模拟一个基于 prompt 的响应
                results.append(f'["模拟的场景描述 {i+1} - 基于 {p[-50:]}..."]')
            return results
    def load_model(name: str):
        return MockLLMClient()

# --- 1. 配置项 ---

# --- 修改：输入路径现在是第一个脚本的输出 ---
INPUT_JSON_PATH = './token_num/5/subgraph_3/example_10/no_graph/logic/combined_logical_pairs_subgraph_format.json'

# 输出结果的JSON文件路径
OUTPUT_JSON_PATH = "./token_num/5/subgraph_3/example_10/no_graph/subgraph/final_descriptions.json"

# 设置同时发送给LLM的并发请求数量
CONCURRENT_REQUESTS = 50  # 您可以根据您API的速率限制来调整这个数值

# --- 2. 核心功能函数 ---

def load_logical_data(filepath: str) -> Dict[str, Dict[str, Any]]:
    """
    从指定的JSON文件中加载逻辑数据条目字典。
    
    返回:
        Dict[str, Dict[str, Any]]: 格式为 {"Subgraph_1": {...}, ...}
    """
    print(f"正在从文件加载数据: {filepath}")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            print(f"[错误] 输入文件不是一个JSON字典（Dictionary）。请检查文件格式。")
            return {}
        print(f"> 成功加载 {len(data)} 条数据 (子图条目)。")
        return data
    except FileNotFoundError:
        print(f"[错误] 输入文件未找到: {filepath}")
        return {}
    except json.JSONDecodeError:
        print(f"[错误] JSON文件格式有误，无法解析: {filepath}")
        return {}

def build_prompt(item: Dict[str, Any]) -> str:
    """为一个逻辑数据条目（一个字典）构建完整的调用提示词。"""
    
    # 警告：此处的 prompt_template 变量已被移除。
    # 您必须在此处粘贴您的 prompt 字符串才能运行代码。
    prompt_template = """
    You are a high-efficiency scenario analyst.
    Task: For the input "Logical_Sentence", generate one fluent and coherent scene description that contains only the facts stated in the logical expression, with no extra wording.  
    If the "Logical_Example" field is not an empty list [], you must append illustrative examples to the sentence whenever the corresponding parent class appears in "Logical_Sentence".  
    The subclasses listed in "Logical_Example" are instances of that parent class and should be added in the form "(e.g., ...)".

    #### Input Format
    {
        "Logical_Sentence": a string representing the logic of a scenario,
        "Logical_Example": a dictionary containing example relationships: subclass belongs to parent class.
    }
    Your job is to produce a scene description for "Logical_Sentence".  
    Whenever a parent class mentioned in "Logical_Sentence" has entries in "Logical_Example", include those subclasses as illustrations in "(e.g., ...)" form.
    Every "Logical_Sentence" scenario description must be phrased as:  "Something is prohibited from doing something."

    #### Output format
    Return a JSON object structured as follows:
    ```json
    [
    "scene description of the logical expression"
    ]```
    #### Input
"""

    # 如果 prompt 为空，返回一个错误提示
    if not prompt_template:
        print("错误: 'prompt_template' 为空。请在 build_prompt 函数中定义 prompt。")
        return "ERROR: PROMPT_TEMPLATE_IS_EMPTY"

    # 将当前的逻辑数据条目格式化为JSON字符串，并附加到模板后面
    input_data_str = json.dumps(item, indent=4)
    return f"{prompt_template}{input_data_str}"

async def call_llm_async(prompts: List[str]) -> List[str]:
    """
    异步地将一批提示词发送给LLM，并解析返回的结果。
    """
    llm_client = load_model("gpt-4.1") 
    
    responses = await llm_client.batch_invoke(prompts, system_prompt="You are a helpful assistant specialized in scenario analysis.")
    
    results = []
    for resp in responses:
        try:
            parsed_list = parse_json_response(resp)
            if parsed_list and isinstance(parsed_list, list) and parsed_list[0]:
                results.append(parsed_list[0]) # 提取列表中的第一个元素
            else:
                results.append("错误：解析失败或返回为空")
        except Exception as e:
            print(f"[警告] 解析某条响应时出错: {resp}。错误信息: {e}")
            results.append(f"错误：无法解析响应。原始返回: {resp}")
            
    return results

async def main():
    """主函数，负责执行整个分析流程。"""
    # 步骤 1: 从JSON文件中加载所有数据
    logical_data = load_logical_data(INPUT_JSON_PATH)
    if not logical_data:
        print("没有需要处理的数据，程序退出。")
        return

    # --- 修改：分离键和值，以保持原始 Subgraph 键 ---
    # 步骤 2: 为每一条数据创建对应的Prompt
    original_keys = list(logical_data.keys())
    logical_items = list(logical_data.values())
    
    all_prompts = [build_prompt(item) for item in logical_items]
    print(f"\n已成功创建 {len(all_prompts)} 条 prompts。")
    # --- 结束修改 ---

    # 步骤 3: 将所有Prompts分组，准备进行并发处理
    tasks = []
    print(f"正在将 prompts 分组，每组最多 {CONCURRENT_REQUESTS} 个，以进行并发API调用。")
    for i in range(0, len(all_prompts), CONCURRENT_REQUESTS):
        prompt_batch = all_prompts[i:i + CONCURRENT_REQUESTS]
        task = call_llm_async(prompt_batch)
        tasks.append(task)
    
    # 步骤 4: 并发执行所有任务并等待结果
    print(f"正在启动 {len(tasks)} 个并发的批量API调用...")
    results_from_gather = await asyncio.gather(*tasks, return_exceptions=True)

    # 步骤 5: 将返回的多批结果“压平”成一个列表，并处理可能出现的异常
    final_scene_descriptions = []
    for group_result in results_from_gather:
        if isinstance(group_result, Exception):
            print(f"[错误] 有一个并发请求批次失败了: {group_result}")
            # 为失败批次的每个 prompt 添加错误占位符
            # 注意：我们不知道这个失败批次的大小，但它最多是 CONCURRENT_REQUESTS
            # 这是一个简化的处理，更健壮的系统会重试或更精确地映射
        elif isinstance(group_result, list):
            final_scene_descriptions.extend(group_result)
        else:
            print(f"[警告] 返回了未知的结果类型: {type(group_result)}")

    print(f"\n所有API调用已完成。共收到 {len(final_scene_descriptions)} 条结果。")
    
    # --- 关键修改：使用原始键重新组合字典 ---
    # 步骤 6: 将结果列表与其原始键 "Subgraph_N" 重新配对
    print("正在将结果格式化为 'Subgraph_N' 字典...")
    
    # 安全检查：确保结果数量与原始键数量匹配
    if len(original_keys) != len(final_scene_descriptions):
        print(f"[严重错误] 原始键的数量 ({len(original_keys)}) 与 LLM 结果的数量 ({len(final_scene_descriptions)}) 不匹配。")
        print("程序将中止，以防数据错位。请检查并发调用中的错误。")
        return

    # 使用 zip 将原始键和结果配对
    formatted_output_data = {
        key: desc
        for key, desc in zip(original_keys, final_scene_descriptions)
    }
    # --- 结束修改 ---

    # 步骤 7: 将最终格式化后的字典保存到输出文件中
    try:
        # 确保输出目录存在
        output_dir = os.path.dirname(OUTPUT_JSON_PATH)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        with open(OUTPUT_JSON_PATH, 'w', encoding='utf-8') as f:
            # 使用 ensure_ascii=False 以正确显示中文字符
            json.dump(formatted_output_data, f, indent=4, ensure_ascii=False)
        print(f"结果已成功保存至: {OUTPUT_JSON_PATH}")
    except Exception as e:
        print(f"[错误] 保存最终结果文件时失败: {e}")

if __name__ == "__main__":
    # 确保您已创建了输入文件，或修改了上面的 INPUT_JSON_PATH 变量。
    asyncio.run(main())

