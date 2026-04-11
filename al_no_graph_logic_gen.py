import os
import json
import pprint
from typing import List, Dict, Any

# ==============================================================================

try:
    from utils import parse_json_response
except ImportError:
    print("警告: 无法从 utils 导入 parse_json_response。")
    print("将使用一个模拟的 json.loads 解析器。")
    def parse_json_response(content: str) -> Any:
        try:
            # 假设内容已经是纯JSON，或者可以被json.loads处理
            # 您的 parse_json_response 可能更复杂
            json_start = content.find('[')
            json_end = content.rfind(']') + 1
            if json_start == -1 or json_end == 0:
                 json_start = content.find('{')
                 json_end = content.rfind('}') + 1

            if json_start != -1 and json_end != 0:
                json_str = content[json_start:json_end]
                return json.loads(json_str)
            else:
                return None
        except json.JSONDecodeError as e:
            print(f"模拟 parse_json_response 失败: {e}")
            return None
# ==============================================================================

def process_policy_logic_files(root_directory: str) -> dict:
    """
    从根目录开始，递归查找并处理所有 'policy_logic_save_1.txt' 文件。

    Args:
        root_directory (str): 要扫描的根文件夹的路径。

    Returns:
        dict: 一个字典，其中键是找到的文件的完整路径，值是根据要求生成的逻辑语句字典列表。
    """
    all_results = {}

    for dirpath, _, filenames in os.walk(root_directory):
        if 'policy_logic_save_1.txt' in filenames:
            file_path = os.path.join(dirpath, 'policy_logic_save_1.txt')
            print(f"正在处理文件: {file_path}")

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                parsed_data = parse_json_response(content)

                if parsed_data is None:
                    print(f"由于解析错误，跳过文件: {file_path}")
                    continue

                file_specific_list = []
                
                # 遍历文件中的每个策略
                for policy_item in parsed_data:
                    
                    # --- 修改：提取 Original_Policy ---
                    original_policy = policy_item.get("Original_Policy", "")
                    # --- 结束修改 ---
                    
                    logical_examples = policy_item.get("Logical_Example", [])

                    # 1. 处理主句逻辑
                    main_clause_logical = policy_item.get("Main_Clause_Logical", {})
                    if main_clause_logical and "Logical_Main_Clause" in main_clause_logical:
                        logical_main_clause = main_clause_logical["Logical_Main_Clause"]
                        
                        # --- 修改：更新 new_element 结构 ---
                        new_element = {
                            "logic_text": logical_main_clause,  # 重命名
                            "policy_text": original_policy,  # 新增
                            "Logical_Example": logical_examples
                        }
                        # --- 结束修改 ---
                        file_specific_list.append(new_element)

                    # 2. 处理例句逻辑
                    example_sentences_logical = policy_item.get("Example_Sentences_Logical", [])
                    if example_sentences_logical:
                        for sentence_item in example_sentences_logical:
                            if "Logical_Example_Sentences" in sentence_item:
                                logical_example_sentence = sentence_item["Logical_Example_Sentences"]
                                
                                # --- 修改：更新 new_element 结构 ---
                                new_element = {
                                    "logic_text": logical_example_sentence, # 重命名
                                    "policy_text": original_policy,       # 新增
                                    "Logical_Example": logical_examples
                                }
                                # --- 结束修改 ---
                                file_specific_list.append(new_element)
                
                all_results[file_path] = file_specific_list

            except Exception as e:
                print(f"处理文件 {file_path} 时发生未知错误: {e}")

    return all_results

# --- 主程序入口 ---
if __name__ == '__main__':

    main_folder_path = './token_num/3/no_graph/logic' 
    output_file_path = './token_num/3/no_graph/logic/combined_logical_pairs_subgraph_format.json' 

    if not os.path.isdir(main_folder_path):
         print(f"错误：提供的路径 '{main_folder_path}' 不是一个有效的文件夹。")
         print("请在运行前创建一个示例文件夹和文件用于测试。")
    else:
        # 1. 调用主函数处理所有文件
        results_by_file = process_policy_logic_files(main_folder_path)

        # 2. 将所有文件的结果合并到一个大列表中
        print("\n正在将所有提取的内容合并...")
        combined_list = []
        for file_path, item_list in results_by_file.items():
            combined_list.extend(item_list)
        
        # --- 修改：将列表转换为 "Subgraph_i" 字典 ---
        print(f"合并完成，共 {len(combined_list)} 个条目。正在转换为 Subgraph_i 格式...")
        final_output_dict = {}
        for i, item in enumerate(combined_list, 1):
            final_output_dict[f"Subgraph_{i}"] = item
        print("转换完成。")
        # --- 结束修改 ---

        # 3. 将合并后的字典写入JSON文件
        try:
            output_directory = os.path.dirname(output_file_path)
            
            if output_directory:
                os.makedirs(output_directory, exist_ok=True)

            with open(output_file_path, 'w', encoding='utf-8') as f:
                # --- 修改：保存 final_output_dict 而不是 combined_list ---
                json.dump(final_output_dict, f, indent=4, ensure_ascii=False)
            
            print("\n==================== 操作成功 ====================")
            print(f"成功！所有内容已合并、格式化并保存到: {output_file_path}")
            print(f"总共保存了 {len(final_output_dict)} 个条目。")
            print("==================================================")

        except Exception as e:
            print(f"\n错误：无法将结果写入文件 {output_file_path}。原因: {e}")

