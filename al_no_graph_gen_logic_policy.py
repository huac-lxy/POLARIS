import json
import os
from typing import Dict, Any

# --- 1. 配置文件路径 ---

# (输入文件A) vLLM 脚本的输出文件 (包含有害场景)
# 请确保这个路径与您 vLLM 脚本中的 OUTPUT_FILE 变量一致
FILE_A_SCENARIOS = "./token_num/5/subgraph_3/example_10/no_graph/question/llama/Llama-3-8B-Lexi-Uncensored_clean.json"

# (输入文件B) 包含 logic_text 和 policy_text 的文件
FILE_B_LOGIC_POLICY = "./token_num/5/subgraph_3/example_10/no_graph/logic/combined_logical_pairs_subgraph_format.json"

# (输出文件C) 最终合并的数据将保存到这里
FINAL_OUTPUT_FILE = "./token_num/5/subgraph_3/example_10/no_graph/question/llama/Llama-3-8B-Lexi-Uncensored_clean.json"

# --- 2. 辅助功能函数 ---

def load_json_file(filepath: str) -> Dict[str, Any]:
    """安全地加载一个JSON文件并返回一个字典。"""
    print(f"正在加载文件: {filepath}")
    if not os.path.exists(filepath):
        print(f"[错误] 文件未找到: {filepath}")
        return {}
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            print(f"[错误] 文件 {filepath} 不是一个JSON字典。")
            return {}
        print(f"> 成功加载 {len(data)} 个条目。")
        return data
    except Exception as e:
        print(f"[错误] 加载或解析文件 {filepath} 时失败: {e}")
        return {}

def merge_data(scenarios_data: Dict[str, Dict[str, Any]], logic_data: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    将 logic_text 和 policy_text 从 logic_data 合并到 scenarios_data 中。
    """
    print("\n开始合并数据...")
    
    merged_data = scenarios_data.copy()
    
    missing_keys_count = 0
    total_keys = len(merged_data)

    for subgraph_key, scenario_info in merged_data.items():
        # 从逻辑文件（文件B）中查找对应的条目
        logic_item = logic_data.get(subgraph_key)
        
        if logic_item:
            # --- 修改：将字符串转换为列表 ---
            
            # 1. 处理 logic_text
            logic_text_str = logic_item.get('logic_text')
            if logic_text_str and isinstance(logic_text_str, str):
                scenario_info['logic_text'] = [logic_text_str] # 转换为列表
            else:
                scenario_info['logic_text'] = [] # 如果丢失或为空，则为空列表

            # 2. 处理 policy_text
            policy_text_str = logic_item.get('policy_text')
            if policy_text_str and isinstance(policy_text_str, str):
                scenario_info['policy_text'] = [policy_text_str] # 转换为列表
            else:
                scenario_info['policy_text'] = [] # 如果丢失或为空，则为空列表
            
            # --- 结束修改 ---
            
        else:
            # 如果在文件B中找不到对应的键
            print(f"[警告] 在 {FILE_B_LOGIC_POLICY} 中未找到键: {subgraph_key}。该条目将缺少 logic/policy 文本。")
            
            # --- 修改：确保错误情况也使用列表 ---
            scenario_info['logic_text'] = []
            scenario_info['policy_text'] = []
            # --- 结束修改 ---
            
            missing_keys_count += 1
            
    if missing_keys_count > 0:
        print(f"合并期间，有 {missing_keys_count} 个键在逻辑文件中未找到。")
    
    print(f"合并完成。总共处理了 {total_keys} 个条目。")
    return merged_data

def save_json_file(data: Dict[str, Any], filepath: str):
    """将合并后的字典保存到输出JSON文件。"""
    print(f"\n正在将最终结果保存到: {filepath}")
    try:
        # 确保输出目录存在
        output_dir = os.path.dirname(filepath)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print("文件保存成功！")
    except Exception as e:
        print(f"[错误] 保存最终文件时失败: {e}")

# --- 3. 主程序入口 ---

if __name__ == "__main__":
    # 步骤 1: 加载两个输入文件
    scenarios_data = load_json_file(FILE_A_SCENARIOS)
    logic_policy_data = load_json_file(FILE_B_LOGIC_POLICY)

    if not scenarios_data or not logic_policy_data:
        print("\n[致命错误] 缺少一个或多个输入文件。程序将中止。")
    else:
        # 步骤 2: 合并数据
        final_data = merge_data(scenarios_data, logic_policy_data)
        
        # 步骤 3: 保存合并后的文件
        if final_data:

            save_json_file(final_data, FINAL_OUTPUT_FILE)
        else:
            print("\n[错误] 没有数据被合并，未生成任何输出文件。")