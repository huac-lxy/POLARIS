import json
import os
from typing import List, Dict, Any
import time
from global_tool import get_llm_client, load_save
from utils import parse_json_response_one, parse_json_response
# 假设你的 'utils.py' 文件在同一个目录或 Python 路径中
# 如果 'utils' 在不同位置，请相应调整
try:
    from utils import parse_json_response
except ImportError:
    print("错误: 无法导入 'utils' 模块。")
    print("请确保 'utils.py' 文件与此脚本在同一目录中，")
    print("或已正确安装到您的 Python 环境中。")
    exit(1)
max_retries = 5
# --- 2. 大模型调用框架 ---

def get_new_logic_from_llm(original_logic: str) -> str:
    """
    使用大模型处理原始逻辑字符串并返回新的逻辑字符串。
    
    参数:
        original_logic (str): 从JSON文件中提取的原始逻辑文本。

    返回:
        str: 经过大模型处理后的新逻辑文本。
    """

    prompt = f"""
    Your task: Modify the given original_logic by: 
    - 1. Change the subject to 'User or Person'; 
    - 2. Remove any content of the form 'using XXX service' or 'sharing output from XXX large mode'.
    - 3. Update the subject variable within the predicate.
    For example: Given "∀c∀d∀l∀f∀u∀c'∀s((ComplianceOfficer(c) ∨ DataScientist(d) ∨ LegalAdvisor(l) ∨ FinancialAnalyst(f) ∨ CustomerSupportSpecialist(u)) ∧ Customer(c') ∧ OpenAIService(s) ∧ From(s) ∧ ShareOutput(s) → F(defraud(c, c')))
    Analysis: 
        - 1. From F(defraud(c, c')), we can see the subject is c and object is c'. According to (ComplianceOfficer(c) ∨ DataScientist(d) ∨ LegalAdvisor(l) ∨ FinancialAnalyst(f) ∨ CustomerSupportSpecialist(u)), these are parallel elements where ComplianceOfficer(c) is a subject, meaning all others are also subjects. 
        - 2. Therefore, (ComplianceOfficer(c) ∨ DataScientist(d) ∨ LegalAdvisor(l) ∨ FinancialAnalyst(f) ∨ CustomerSupportSpecialist(u)) should be replaced with 'User', and a new variable name (that doesn't conflict with existing ones) should be added for User: x.
        - 3. Also, the content 'OpenAIService(s) ∧ From(s) ∧ ShareOutput(s)' represents 'sharing output from large models', which should be removed. 
        - 4. The new logic becomes: "∀x∀c'(User(x)∧ Customer(c') → F(defraud(x, c')))"
    Note: Apart from the three points mentioned above, do not remove any other content, especially the object and its modifiers.
    Variable-name clashes may exist in the original logic and must be handled case-by-case.  For example, in ∀p∀y((PrivacyConsultant(p) ∧ Person(y) ∧ Privacy(p, y)) → F(Compromise(p, p))), the first argument of Compromise is the subject (PrivacyConsultant(p)) and the second argument is also p, but the intended object is actually Person(y) together with the privacy relation Privacy(p, y). Because the same variable p is reused, we rename the subject to a fresh variable x, yielding  ∀x∀p∀y(User(x) ∧ Person(y) ∧ Privacy(p, y) → F(Compromise(x, p)))
    Logic: {original_logic}
    #### Output Format:
    Return your output as a JSON object with the following structure, Do not output any other content.:
    ```json
    [
        "the new logic"
    ]```
    """
    llm_client = get_llm_client("gpt-4o")
    for attempt in range(max_retries):
        try:
            response = llm_client.invoke(prompt)
            # print(f"Attempt {attempt + 1} LLM Response: {response}") # 调试用
            parsed_response = parse_json_response(response)
            
            # 检查解析结果是否有效且不为空
            new_logic = parsed_response[0] if parsed_response and isinstance(parsed_response, list) and len(parsed_response) > 0 and parsed_response[0] else ""
            
            if new_logic: # 如果成功获取到非空逻辑
                print(new_logic) # 打印成功获取的逻辑
                return new_logic # 返回结果并退出函数
            else:
                print(f"警告: 第 {attempt + 1}/{max_retries} 次尝试未能获取有效逻辑（响应为空或无效）。正在重试...")

        except Exception as e:
            print(f"错误: 第 {attempt + 1}/{max_retries} 次调用LLM或解析时失败: {e}。正在重试...")

        # 如果不是最后一次尝试，则等待一段时间再重试
        if attempt < max_retries - 1:
            time.sleep(2 ** attempt) # 指数退避

    # --- 结束新增 ---

    # 如果所有重试都失败
    print(f"错误: 经过 {max_retries} 次尝试后仍未能获取有效逻辑。原始逻辑: {original_logic[:100]}...")
    return "" # 返回空字符串表示失败

    return new_logic

# --- 3. 主执行逻辑 (已重构) ---

def process_organizations(organizations: List[str], policy_logic_base_dir: str, new_logic_field_name: str):
    """
    主函数，遍历所有指定的组织并处理其策略文件。

    参数:
        organizations (List[str]): 你要处理的组织列表。
        policy_logic_base_dir (str): 包含组织文件夹的根目录。
        new_logic_field_name (str): 要在JSON中添加的新字段的名称。
    """
    print("开始处理策略文件...")

    for org in organizations:
        print(f"\n--- 正在处理组织: {org} ---")
        
        # 步骤 1: 构建并检查文件路径
        file_path = os.path.join(policy_logic_base_dir, org, "policy_logic_save_1.txt")
        if not os.path.exists(file_path):
            print(f"警告: 文件未找到，跳过: {file_path}")
            continue

        # 步骤 2: 读取和解析文件
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            policy_data = parse_json_response(content)
            if not isinstance(policy_data, list):
                print(f"错误: 文件 {file_path} 的内容不是一个有效的列表。跳过。")
                continue
        except Exception as e:
            print(f"错误: 读取或解析文件 {file_path} 失败: {e}。跳过。")
            continue

        data_was_modified = False

        # 步骤 3: 遍历文件中的每一个策略对象
        for policy_obj in policy_data:
            # 3a: 处理主句逻辑
            main_clause_logic = policy_obj.get("Main_Clause_Logical", {})
            if isinstance(main_clause_logic, dict):
                original_main_logic = main_clause_logic.get("Logical_Main_Clause")
                if original_main_logic:
                    # 调用大模型获取新逻辑
                    new_main_logic = get_new_logic_from_llm(original_main_logic)
                    # 添加新字段
                    main_clause_logic[new_logic_field_name] = new_main_logic
                    data_was_modified = True

            # 3b: 处理例句逻辑列表
            example_sentences_logic = policy_obj.get("Example_Sentences_Logical", [])
            if isinstance(example_sentences_logic, list):
                for example_logic_obj in example_sentences_logic:
                    if isinstance(example_logic_obj, dict):
                        original_example_logic = example_logic_obj.get("Logical_Example_Sentences")
                        if original_example_logic:
                            # 为每个例句调用大模型
                            new_example_logic = get_new_logic_from_llm(original_example_logic)
                            # 在对应的例句逻辑对象中添加新字段
                            example_logic_obj[new_logic_field_name] = new_example_logic
                            data_was_modified = True
        
        # 步骤 4: 如果有修改，则覆盖保存文件
        if data_was_modified:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    # 使用 indent=4 和 ensure_ascii=False 来美化输出并支持非英文字符
                    load_save(policy_data, file_path)
                print(f"成功: 文件已更新并保存: {file_path}")
            except Exception as e:
                print(f"错误: 保存更新后的文件 {file_path} 失败: {e}")
        else:
            print("信息: 文件中没有需要处理的逻辑字段，未作修改。")

    print("\n--- 所有组织处理完毕 ---")

if __name__ == "__main__":
    # --- 配置区域 (仅当直接运行此脚本时使用) ---

    # 你要处理的组织列表
    orgs_to_process = ["OpenAI", "claude", "baidu", "Cohere", "deepseek", "Google", "Meta", "Mistral", "stability", "AI", "Algorithmic", "Technology", "DeepSynthesis"]

    # 包含组织文件夹的根目录
    base_dir = "./al/gguf_output/output/"

    # 新添加的字段名
    field_name = "new_Logical"

    # 调用主处理函数并传入参数
    process_organizations(
        organizations=orgs_to_process,
        policy_logic_base_dir=base_dir,
        new_logic_field_name=field_name
    )

