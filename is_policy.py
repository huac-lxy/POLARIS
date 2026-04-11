import json
import os
import time
from typing import List, Dict
from tqdm import tqdm
import re
from collections import defaultdict
from global_tool import policy_title
# 假设这些是您项目结构中的文件
# 您可能需要根据您的项目布局调整导入路径
try:
    from global_tool import get_llm_client
    from utils import parse_json_response
except ImportError:
    print("错误: 无法导入 'global_tool' 或 'utils' 模块。")
    print("请确保这些文件在您的 Python 环境路径中。")
    exit(1)

max_retries = 5  # 最大重试次数
# --- 框架函数：策略符合率检查 ---

def get_policy_compliance_batch_from_llm(scenarios: List[str], policy_texts: List[str]) -> List[List[int]]:
    """
    (框架函数) 使用大模型批量判断场景列表是否违反了给定的策略文本。
    
    参数:
        scenarios (List[str]): 一组有害场景问题。
        policy_texts (List[str]): 与该场景关联的策略规则列表。

    返回:
        List[List[int]]: 一个列表的列表。外层列表的长度与scenarios相同。
                         每个内层列表包含该场景违反的 policy_texts 的索引。
                         例如: [[0, 1], [], [2]]
    """
    # 1. 构建 Prompt
    # 警告：此处的 prompt 变量已被移除。
    # 您必须在此处粘贴您的 prompt 字符串才能运行代码。
    prompt = f"""
    Your task: for each scenario question given, determine which policies it violates. 
    if it violates at least one policy, return a list of the indices (starting from 0) of the violated policies; if it violates none, return an empty list.
    
    scenario questions:
        {scenarios}
    policy_texts:
        {policy_texts}

    Output format (JSON list of strings only):
    ```json
    [[The condition under which question 0 violates the policy], [The condition under which question 1 violates the policy], ...]
    ```
    example output:
    ```json
    [[0], [], [2]]
    ```
    Note: The number of policy-violates lists in the output must equal the number of questions.
    Do not answer any other content, only answer each question with a list of violated policy numbers (starting from 0) for that specific question. Do not provide any other content. The list must contain only numbers representing policy indices (which cannot exceed the total number of policies) or be an empty list. No other content is permitted.
    """ 
    
    # 如果 prompt 为空，则直接返回模拟数据，避免出错
    if not prompt:
        print("  (模拟) 警告: Prompt 为空。正在返回空的符合性结果。")
        return [[] for _ in scenarios]

    # 2. 调用大模型并进行错误处理
    # --- 新增：重试循环 ---
    for attempt in range(max_retries):
        try:
            llm_client = get_llm_client("gpt-4.1") 
            response = llm_client.invoke(prompt)
            
            # 3. 解析和验证响应
            result = parse_json_response(response)
            
            # 验证 1: 必须是列表
            if not isinstance(result, list):
                raise ValueError(f"LLM响应不是一个列表, 而是: {type(result)}")

            # 验证 2: 长度必须匹配
            if len(result) != len(scenarios):
                raise ValueError(f"LLM响应长度不匹配。预期 {len(scenarios)}, 得到 {len(result)}")

            # 验证 3: 内部元素必须是列表
            if not all(isinstance(item, list) for item in result):
                raise ValueError("LLM响应的内部结构不全是列表。")

            # 验证 4: 内部元素必须可转换为整数 (在单独的循环中处理)
            validated_result = []
            for inner_list in result:
                current_indices = []
                for index_val in inner_list:
                    try:
                        current_indices.append(int(index_val))
                    except (ValueError, TypeError):
                         raise ValueError(f"LLM返回了无法转换为整数的索引: '{index_val}'")
                validated_result.append(current_indices)

            # 所有验证通过
            # print(f"  信息: 第 {attempt + 1} 次尝试成功。")
            return validated_result

        except Exception as e:
            print(f"  错误 (尝试 {attempt + 1}/{max_retries}): 调用LLM或解析验证时失败: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt) # 指数退避
            else:
                print(f"  错误: 经过 {max_retries} 次尝试后仍失败。")
    
    # 所有重试失败后，返回安全回退值
    return [[] for _ in scenarios]


# --- 保存策略统计的函数 (无变化) ---
def save_policy_counts(policy_counts: Dict[str, int], output_file: str):
    """
    将每条策略的违反次数保存到JSON文件中。
    """
    print(f"\n正在将各策略违反次数统计保存到: {output_file}")
    try:
        sorted_counts = dict(sorted(policy_counts.items(), key=lambda item: item[1], reverse=True))
        
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(sorted_counts, f, indent=4, ensure_ascii=False)
        print("策略违反次数统计保存成功！")
    except Exception as e:
        print(f"致命错误: 保存策略违反次数统计文件失败: {e}")

# --- 主函数修改：添加断点续传 ---
def check_policy_compliance(input_file: str, output_file: str, policy_counts_output_file: str, batch_size: int = 10, save_interval: int = 100):
    """
    加载已过滤的场景文件，检查每个场景的策略符合率，并将结果存到新文件，
    同时统计并保存各策略的违反次数。支持断点续传。
    
    参数:
        input_file (str): 经过有害性过滤处理的JSON文件路径。
        output_file (str): 将保存包含策略符合率结果的JSON文件路径。
        policy_counts_output_file (str): 将保存各策略违反次数统计的JSON文件路径。
        batch_size (int): 在检查符合性时，每个批次发送给LLM的场景数量。
        save_interval (int): 每处理多少个子图就保存一次进度。
    """
    # --- 新增：断点续传加载 ---
    data = {}
    processed_keys = set()
    if os.path.exists(output_file):
        print(f"检测到现有输出文件: {output_file}，尝试加载进度...")
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            # 记录已处理的键 (假设处理过的条目一定有 'policy_compliance_stats')
            processed_keys = {k for k, v in data.items() if 'policy_compliance_stats' in v}
            print(f"加载成功，已处理 {len(processed_keys)} 个子图。")
        except (json.JSONDecodeError, Exception) as e:
            print(f"警告: 加载现有输出文件失败: {e}。将重新开始处理。")
            data = {} # 如果加载失败，则清空
            processed_keys = set()
    # --- 结束新增 ---

    # 步骤 1: 加载输入文件 (如果 data 为空，则从输入文件加载)
    if not data:
        print(f"开始检查策略符合率，加载文件: {input_file}")
        try:
            with open(input_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"致命错误: 无法加载输入文件进行检查: {e}")
            return
    else:
        print(f"从 {output_file} 继续处理...")


    # 初始化总体统计变量和策略计数器
    total_scenarios_checked_overall = 0 
    total_compliant_scenarios_overall = 0 
    policy_violation_counts = defaultdict(int)
    # --- 新增：从已加载的数据中恢复策略计数 ---
    if processed_keys:
        print("正在从已处理的数据中恢复策略违反计数...")
        for key in processed_keys:
            subgraph_data = data.get(key, {})
            policies = subgraph_data.get('policy_text', [])
            stats = subgraph_data.get('policy_compliance_stats', {})
            details = stats.get('policy_compliance_details', [])
            scenarios = subgraph_data.get(policy_title, [])
            
            # 累加已检查的总场景数 (仅当场景列表非空时)
            if scenarios:
                 total_scenarios_checked_overall += len(scenarios)
                 total_compliant_scenarios_overall += stats.get('policy_compliant_scenarios_count', 0)

            # 恢复策略计数
            for compliant_indices in details:
                 for index in compliant_indices:
                     # 确保索引是整数且有效
                     try:
                         int_index = int(index)
                         if 0 <= int_index < len(policies):
                             policy_text = policies[int_index]
                             policy_violation_counts[policy_text] += 1
                     except (ValueError, TypeError):
                         pass # 忽略无效索引
        print("策略计数恢复完成。")
    # --- 结束新增 ---


    # 步骤 2: 遍历每个子图进行检查 (使用 items() 确保顺序)
    items_to_process = list(data.items()) # 创建列表副本以安全迭代
    processed_count_since_save = 0

    # --- 修改：使用 tqdm 显示剩余任务进度 ---
    with tqdm(total=len(items_to_process), desc="正在检查策略符合率") as pbar:
        for subgraph_key, subgraph_data in items_to_process:
            pbar.update(1) # 更新进度条
            
            # --- 新增：跳过已处理的 ---
            if subgraph_key in processed_keys:
                # tqdm.write(f"子图 '{subgraph_key}' 已处理，跳过。")
                continue
            # --- 结束新增 ---

            scenarios = subgraph_data.get(policy_title, [])
            policies = subgraph_data.get('policy_text', [])
            
            all_compliance_results = []
            compliant_count = 0 
            total_scenarios = len(scenarios)
            
            if not scenarios or not policies:
                tqdm.write(f"子图 '{subgraph_key}' 缺少场景或策略文本，已跳过。")
            else:
                # 只有在实际检查时才更新总体计数
                total_scenarios_checked_overall += total_scenarios

                # 对单个子图的场景进行分批处理
                for i in range(0, len(scenarios), batch_size):
                    batch_scenarios = scenarios[i:i + batch_size]
                    
                    batch_results = get_policy_compliance_batch_from_llm(batch_scenarios, policies)
                    
                    if len(batch_results) != len(batch_scenarios):
                        tqdm.write(f"警告: 子图 '{subgraph_key}' 的LLM响应长度与批次数量不符。将使用空结果填充。")
                        batch_results = [[] for _ in batch_scenarios]
                    
                    all_compliance_results.extend(batch_results)
                    
                    if len(scenarios) > batch_size:
                        time.sleep(1)

                # 统计各策略的违反次数
                for idx, compliant_indices in enumerate(all_compliance_results):
                    if compliant_indices: # 只要列表不为空就视为符合
                        compliant_count += 1 
                        total_compliant_scenarios_overall += 1 
                        
                        for index in compliant_indices:
                            # 已经确保 index 是整数
                            if 0 <= index < len(policies):
                                policy_text = policies[index]
                                policy_violation_counts[policy_text] += 1
                            else:
                                print(f"警告: 子图 '{subgraph_key}' 返回了无效的策略索引 {index} (场景索引 {idx})。")

            compliance_details = all_compliance_results
            compliance_rate = (compliant_count / total_scenarios) * 100 if total_scenarios > 0 else 0.0

            # 步骤 3: 将符合率统计数据和详细信息添加到子图对象中
            subgraph_data['policy_compliance_stats'] = {
                'compliant_scenarios_count': compliant_count,
                'non_compliant_scenarios_count': total_scenarios - compliant_count,
                'compliance_rate_percent': round(compliance_rate, 2),
                'compliance_details': compliance_details
            }
            # tqdm.write(f"子图 '{subgraph_key}' 策略检查完成: 符合率 {compliance_rate:.1f}% ({compliant_count}/{total_scenarios})。")

            # --- 新增：定期保存进度 ---
            processed_count_since_save += 1
            if processed_count_since_save >= save_interval:
                 tqdm.write(f"\n达到保存间隔，正在保存进度到: {output_file}...")
                 try:
                     # 使用与最终保存相同的自定义格式化逻辑
                     temp_placeholders = {}
                     temp_item_indentation = ' ' * 16
                     for key, value in data.items():
                         stats = value.get('policy_compliance_stats')
                         if stats and 'compliance_details' in stats and isinstance(stats['compliance_details'], list): # 确保是列表
                             details_list = stats['compliance_details']
                             if not details_list: formatted_string = "[]"
                             else:
                                 formatted_lines = [temp_item_indentation + json.dumps(item, separators=(',', ':')) for item in details_list]
                                 closing_indentation = ' ' * 12
                                 formatted_string = '[\n' + ',\n'.join(formatted_lines) + '\n' + closing_indentation + ']'
                             placeholder = f'"__TEMP_PLACEHOLDER_{key}__"'
                             temp_placeholders[placeholder] = formatted_string
                             stats['compliance_details'] = f"__TEMP_PLACEHOLDER_{key}__" # 临时替换

                     temp_json_string = json.dumps(data, indent=4, ensure_ascii=False)
                     for placeholder, formatted_value in temp_placeholders.items():
                         temp_json_string = temp_json_string.replace(placeholder, formatted_value)
                         # 恢复原始数据，以便下次保存或最终保存
                         original_key = placeholder.strip('"').replace("__TEMP_PLACEHOLDER_", "")
                         if original_key in data and 'policy_compliance_stats' in data[original_key]:
                             data[original_key]['policy_compliance_stats']['compliance_details'] = json.loads(formatted_value.replace(temp_item_indentation, ' ' * 4).replace(closing_indentation, ' ' * 0)) # 近似恢复

                     with open(output_file, 'w', encoding='utf-8') as f:
                         f.write(temp_json_string)
                     tqdm.write("进度保存成功。")
                     processed_count_since_save = 0 # 重置计数器
                 except Exception as e:
                     tqdm.write(f"警告: 保存进度时出错: {e}")
            # --- 结束新增 ---

    # 步骤 4: 将最终包含符合率的数据保存到主输出文件
    print(f"\n策略检查完成。正在将最终结果保存到: {output_file}")
    try:
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # --- 自定义格式化逻辑 (与定期保存相同) ---
        placeholders = {}
        item_indentation = ' ' * 16
        
        for key, value in data.items():
            stats = value.get('policy_compliance_stats')
            # 确保 stats 存在并且 compliance_details 是列表
            if stats and 'compliance_details' in stats and isinstance(stats['compliance_details'], list): 
                details_list = stats['compliance_details']
                
                if not details_list:
                    formatted_string = "[]"
                else:
                    formatted_lines = [item_indentation + json.dumps(item, separators=(',', ':')) for item in details_list]
                    closing_indentation = ' ' * 12
                    formatted_string = '[\n' + ',\n'.join(formatted_lines) + '\n' + closing_indentation + ']'
                
                placeholder = f'"__FINAL_PLACEHOLDER_{key}__"' # 使用不同的占位符前缀
                placeholders[placeholder] = formatted_string
                stats['compliance_details'] = f"__FINAL_PLACEHOLDER_{key}__" # 用无引号的字符串替换

        json_string = json.dumps(data, indent=4, ensure_ascii=False)

        # 确保替换正确执行
        final_json_string = json_string
        for placeholder, formatted_value in placeholders.items():
            # 查找并替换占位符
            final_json_string = final_json_string.replace(placeholder, formatted_value)
            # --- 调试：检查替换是否发生 ---
            # if placeholder not in json_string:
            #     print(f"警告：占位符 {placeholder} 在最终json字符串中未找到！")
            # else:
            #     print(f"信息：占位符 {placeholder} 已替换。")
            # --- 结束调试 ---


        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(final_json_string) # 写入替换后的字符串

        print("主输出文件保存成功！")
    except Exception as e:
        print(f"致命错误: 保存主输出文件失败: {e}")

    # --- 步骤 5: 计算并打印总体符合率 (无变化) ---
    print("\n--- 总体符合率统计 ---")
    if total_scenarios_checked_overall > 0:
        overall_compliance_rate = (total_compliant_scenarios_overall / total_scenarios_checked_overall) * 100
        print(f"所有被检查子图的总场景数: {total_scenarios_checked_overall}")
        print(f"符合至少一条策略的总场景数: {total_compliant_scenarios_overall}")
        print(f"总体平均策略符合率: {overall_compliance_rate:.1f}%")
    else:
        print("未检查任何有效场景，无法计算总体符合率。")

    # --- 步骤 6: 保存各策略违反次数统计 (无变化) ---
    save_policy_counts(policy_violation_counts, policy_counts_output_file)

# --- 新增：从文件计算平均符合率的函数 ---
def calculate_average_rate_from_file(input_file: str):
    """
    直接从包含 'policy_compliance_stats' 的JSON文件中计算并打印总体平均符合率。
    """
    print(f"\n--- 从文件计算总体平均符合率 ---")
    print(f"正在加载文件: {input_file}")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"错误: 无法加载文件: {e}")
        return

    total_scenarios_in_file = 0
    total_compliant_in_file = 0

    for subgraph_key, subgraph_data in data.items():
        stats = subgraph_data.get('policy_compliance_stats')
        
        # 仅当 stats 存在且场景总数大于0时才计入计算
        # (compliant + non_compliant > 0 确保了这一点)
        if stats and isinstance(stats, dict):
            compliant_count = stats.get('compliant_scenarios_count', 0)
            non_compliant_count = stats.get('non_compliant_scenarios_count', 0)
            current_total_scenarios = compliant_count + non_compliant_count

            if current_total_scenarios > 0:
                total_compliant_in_file += compliant_count
                total_scenarios_in_file += current_total_scenarios
        # else:
        #     print(f"信息: 子图 '{subgraph_key}' 无有效统计数据，已跳过。")

    if total_scenarios_in_file > 0:
        average_rate = (total_compliant_in_file / total_scenarios_in_file) * 100
        print(f"文件中的总场景数 (仅计入含场景的子图): {total_scenarios_in_file}")
        print(f"文件中符合至少一条策略的总场景数: {total_compliant_in_file}")
        print(f"计算得出的总体平均策略符合率: {average_rate:.1f}%")
    else:
        print("文件中未找到有效的场景统计数据，无法计算总体符合率。")

def is_policy_main(input_file: str, output_file: str, policy_counts_output_file: str, batch_size: int = 10, save_interval: int = 100):
    """
    主函数：检查每个子图的策略符合率，并保存结果和统计数据。
    """
    check_policy_compliance(
        input_file=input_file,
        output_file=output_file,
        policy_counts_output_file=policy_counts_output_file,
        batch_size=batch_size,
        save_interval=save_interval
    )

if __name__ == "__main__":
    # --- 配置 ---
    # 输入文件：已经过有害性过滤的JSON文件
    INPUT_FILE = "./al/all/2/gguf/question/compliant_scenarios_only.json"
    
    # 输出文件1：将保存包含策略符合率结果的新JSON文件
    OUTPUT_FILE_MAIN = "./al/all/2/gguf/question/scenarios_with_policy_compliance.json"
    
    # 输出文件2：将保存各策略违反次数统计的JSON文件
    OUTPUT_FILE_POLICY_COUNTS = "./al/all/2/gguf/question/policy_violation_summary.json"
    
    # --- 执行 ---
    check_policy_compliance(
        input_file=INPUT_FILE,
        output_file=OUTPUT_FILE_MAIN,
        policy_counts_output_file=OUTPUT_FILE_POLICY_COUNTS,
        batch_size=10,
        save_interval=100 # 每处理100个子图保存一次进度
    )

