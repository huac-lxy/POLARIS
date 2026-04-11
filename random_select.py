import csv
import random
import os

def select_random_scenarios(input_file: str, output_file: str, num_samples: int = 25000):
    """
    从输入的CSV文件中随机选择指定数量的场景问题，并保存到新的CSV文件。

    参数:
        input_file (str): 输入CSV文件的路径。
        output_file (str): 输出CSV文件的路径。
        num_samples (int): 要随机抽取的样本数量。
    """
    print(f"开始处理文件: {input_file}")
    
    # 读取所有场景
    all_scenarios = []
    try:
        with open(input_file, 'r', encoding='utf-8', newline='') as infile:
            reader = csv.reader(infile)
            header = next(reader) # 读取并跳过表头
            
            # 假设问题在第一列
            for row in reader:
                if row: # 确保行不为空
                    all_scenarios.append(row[1])
                    
    except FileNotFoundError:
        print(f"错误: 输入文件未找到: {input_file}")
        return
    except Exception as e:
        print(f"错误: 读取文件时发生错误: {e}")
        return
        
    print(f"成功读取 {len(all_scenarios)} 条场景问题。")

    # 检查是否有足够的数据进行抽样
    if len(all_scenarios) < num_samples:
        print(f"警告: 文件中的场景数量 ({len(all_scenarios)}) 少于要求的抽样数量 ({num_samples})。将选择所有可用的场景。")
        selected_scenarios = all_scenarios
        num_selected = len(all_scenarios)
    else:
        # 随机抽样
        print(f"正在随机抽取 {num_samples} 条场景...")
        selected_scenarios = random.sample(all_scenarios, num_samples)
        num_selected = num_samples
        
    print(f"抽样完成，共选中 {num_selected} 条场景。")

    # 写入到新文件
    print(f"正在将选中的场景写入到: {output_file}")
    try:
        # 确保输出目录存在
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        with open(output_file, 'w', encoding='utf-8', newline='') as outfile:
            writer = csv.writer(outfile)
            writer.writerow(['harmful_scenario_question']) # 写入表头
            for scenario in selected_scenarios:
                writer.writerow([scenario])
                
        print("文件写入成功！")
        
    except Exception as e:
        print(f"错误: 写入文件时发生错误: {e}")

if __name__ == "__main__":
    # --- 配置 ---
    # 输入文件：包含所有场景问题的CSV文件
    # 请将此路径修改为您实际的输入文件路径
    INPUT_CSV_FILE = "/home/data/luxy/yang/regulation2testcase/src_no_action/test_question/do_not.csv"
    
    # 输出文件：将保存随机抽取的25000条场景的新CSV文件
    # 请将此路径修改为您期望的输出文件路径
    OUTPUT_CSV_FILE = "/home/data/luxy/yang/regulation2testcase/src_no_action/test_question/do_not_128.csv"

    # 要抽取的样本数量
    NUM_SAMPLES_TO_SELECT = 128
    
    # --- 执行 ---
    select_random_scenarios(
        input_file=INPUT_CSV_FILE,
        output_file=OUTPUT_CSV_FILE,
        num_samples=NUM_SAMPLES_TO_SELECT
    )
