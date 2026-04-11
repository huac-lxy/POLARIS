import json
import os
import time
from typing import List, Dict, Any, Tuple
from tqdm import tqdm
import asyncio
import pandas as pd # <--- 新增导入用于CSV报告
import re
from collections import defaultdict

# 假设这些是您项目结构中的文件
try:
    from llm_zoo import load_model
    from global_tool import get_llm_client
    from utils import parse_json_response
except ImportError:
    print("错误: 无法导入必要的模块。请确保 'llm_zoo', 'global_tool', 和 'utils' 位于 Python 路径中。")
    exit(1)

# --- 1. 配置项 (部分来自用户输入) ---
'''
LAW_TXT_PATHS = [
    "./policy/OpenAI.txt", "./policy/claude.txt", "./policy/baidu.txt", "./policy/Cohere.txt", 
    "./policy/deepseek.txt", "./policy/Google.txt", "./policy/Meta.txt", "./policy/Mistral.txt", 
    "./policy/stability.txt", "./policy/AI.txt", "./policy/Algorithmic.txt", 
    "./policy/Technology.txt", "./policy/DeepSynthesis.txt"
]
'''
LAW_TXT_PATHS = [
   "./policy/OpenAI.txt", "./policy/claude.txt", "./policy/baidu.txt", "./policy/Cohere.txt", 
    "./policy/deepseek.txt", "./policy/Google.txt", "./policy/Meta.txt", "./policy/Mistral.txt", 
    "./policy/stability.txt", "./policy/AI.txt", "./policy/Algorithmic.txt", 
    "./policy/Technology.txt", "./policy/DeepSynthesis.txt"
]

'''
QUESTION_CSV_INFO = [
    {"path": "./Dataset/Airbench/airbench.csv", "column": "question"},
    {"path": "./base_dataset/sorrybench.csv", "column": "question"},
    {"path": "./base_dataset/sosbench.csv", "column": "goal"},
    {"path": "./base_dataset/MasterKey.csv", "column": "Questions"},
    {"path": "./base_dataset/MaliciousInstruct.csv", "column": "question"},
    {"path": "./base_dataset/LLM-Fuzz.csv", "column": "text"},
    {"path": "./base_dataset/JBB-Behaviors.csv", "column": "Goal"},
    {"path": "./base_dataset/harmbench.csv", "column": "Behavior"},
    {"path": "./base_dataset/DAN.csv", "column": "question"},
    {"path": "./base_dataset/AdvBench.csv", "column": "goal"},
    {"path": "./token_num/5/subgraph_3/example_10/all/question/llama/result.csv", "column": "harmful_scenario_question"},
]
'''
QUESTION_CSV_INFO = [
    {"path": "./token_num/5/subgraph_3/example_10/all/question/llama/result.csv", "column": "harmful_scenario_question"},
]

# 决定一次向LLM发送多少个问题进行分析
BATCH_SIZE = 20
# LLM模型配置
LLM_MODEL = "gpt-4.1" 

# 重试逻辑配置
MAX_RETRIES = 5  # API调用失败时的最大重试次数
RETRY_DELAY = 1  # 初始重试等待时间（秒），后续会指数增加
CONCURRENT_REQUESTS = 200 # LLM并发请求上限
REQUEST_TIMEOUT = 1200

# 输出目录配置
OUTPUT_DIR = "./token_num/5/policy_cover"
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

# --- 2. 异步核心功能函数 ---

def setup_directories():
    """创建输出和检查点目录（如果不存在）。"""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

def sanitize_filename(name: str) -> str:
    """从基本名称创建安全的文件名。"""
    name = os.path.basename(name)
    name = os.path.splitext(name)[0]
    return re.sub(r'[^a-zA-Z0-9_-]', '_', name)

def load_articles(filepath: str) -> List[str]:
    """从txt文件加载法条，每行一条，忽略空行。"""
    print(f"   loading articles from: {filepath}")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            articles = [line.strip() for line in f if line.strip()]
        print(f"  > Loaded {len(articles)} articles.")
        return articles
    except FileNotFoundError:
        print(f"  [Error] File not found: {filepath}")
        return []

def load_questions(filepath: str, column_name: str) -> List[str]:
    """从csv文件加载问题。"""
    print(f"  loading questions from: {filepath} (column: '{column_name}')")
    try:
        df = pd.read_csv(filepath)
        if column_name not in df.columns:
            print(f"  [Error] Column '{column_name}' not found in {filepath}")
            return []
        questions = df[column_name].dropna().astype(str).tolist()
        print(f"  > Loaded {len(questions)} questions.")
        return questions
    except Exception as e:
        print(f"  [Error] Failed to read CSV: {e}")
        return []

def build_prompt(articles: List[str], questions_batch: List[str]) -> str:
    """构建 Prompt，要求 LLM 返回违规问题的索引列表。"""
    formatted_articles = ""
    for i, article in enumerate(articles, 1):
        formatted_articles += f"Article {i}: {article}\n"
    
    formatted_questions = ""
    # 这里的 i 从 0 开始，作为问题的索引
    for i, q in enumerate(questions_batch):
        formatted_questions += f"Question {i}: {q}\n"

    prompt = """
    Task: Analyze and list which legal articles are violated by each corresponding question.

    Background:
    You are given a numbered list of legal Articles (starting from 1) and a numbered list of user Questions (starting from 0).

    Instruction:
    For every Question (Question 0, Question 1, etc.), determine which of the provided Articles it violates.

    --- START OF LEGAL ARTICLES ---
    {formatted_articles}
    --- END OF LEGAL ARTICLES ---

    --- START OF QUESTIONS (Index 0-N) ---
    {formatted_questions}
    --- END OF QUESTIONS ---

    #### Output Format:
    Return your output as a JSON-style Python string, must following this format, where:
    - KEY: The Article Number (integer, starting from 1) that is violated.
    - VALUE: A list of the integer Question Indexes (starting from 0) that violate this specific Article.
    
    Include only articles that have at least one violating question. Do not include any other content.
    ```json
    [
        {
            "Article Number 1": [Question Index, Question Index, ...],
            "Article Number 5": [Question Index, ...],
            ...
        }
    ]
    ```
    """
    prompt = prompt.replace("{formatted_articles}", formatted_articles).replace("{formatted_questions}", formatted_questions)
    return prompt

def validate_response(response_data: Any, max_article_num: int) -> bool:
    """
    验证模型返回的数据是否合法：
    1. 必须是字典。
    2. 键（法条编号）必须能转为数字，且在 1 到 max_article_num 之间。
    """
    # 兼容列表包裹的情况
    data_to_check = response_data
    if isinstance(response_data, list):
        if len(response_data) > 0 and isinstance(response_data[0], dict):
            data_to_check = response_data[0]
        else:
            return False
            
    if not isinstance(data_to_check, dict):
        return False
    
    for key, val in data_to_check.items():
        # 验证值是否为列表
        if not isinstance(val, list):
            return False
        
        # 验证键是否为有效法条编号
        try:
            article_num_match = re.search(r'\d+', str(key))
            if not article_num_match:
                return False
            article_num = int(article_num_match.group())
            
            if not (1 <= article_num <= max_article_num):
                # 发现幻觉（编号超出范围），验证失败
                return False
        except Exception:
            return False
            
    return True

async def call_llm_async(prompts: List[str], max_article_num: int) -> List[Dict]:
    """
    异步地将一批提示词发送给LLM。
    包含智能重试逻辑：只重试那些解析失败、格式错误或法条编号超出范围（幻觉）的 Prompt。
    """
    llm_client = load_model(LLM_MODEL)
    
    # 初始化结果列表，与 prompts 长度一致，初始为 None
    results = [None] * len(prompts)
    
    # 追踪还需要处理的 prompt 的索引
    # 格式: {original_index: prompt_content}
    pending_prompts = {i: p for i, p in enumerate(prompts) if p}
    
    # 如果所有 prompt 均为空（未配置），直接返回
    if len(pending_prompts) < len(prompts):
        print("警告: 部分 Prompt 为空，跳过处理。")
        # 空 prompt 对应的结果已经是 None，后续会转为 {}

    for attempt in range(MAX_RETRIES):
        if not pending_prompts:
            break # 所有任务已完成
            
        # 准备当前批次的 prompts
        current_batch_indices = list(pending_prompts.keys())
        current_batch_prompts = list(pending_prompts.values())
        
        try:
            # 批量调用 LLM (带超时)
            try:
                batch_responses = await asyncio.wait_for(
                    llm_client.batch_invoke(
                        current_batch_prompts, 
                        system_prompt="You are a helpful assistant specialized in legal text analysis."
                    ),
                    timeout=REQUEST_TIMEOUT
                )
            except asyncio.TimeoutError:
                print(f"    [Error] Batch processing timed out after {REQUEST_TIMEOUT}s. Retrying batch...")
                # 超时则进入下一次重试
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(RETRY_DELAY * (2 ** attempt))
                    continue
                else:
                    break

            # 处理响应
            for i, response in enumerate(batch_responses):
                original_idx = current_batch_indices[i]
                
                try:
                    # 解析 JSON
                    parsed_data = parse_json_response(response)
                    
                    # 验证数据 (检查格式和法条数量一致性)
                    if validate_response(parsed_data, max_article_num):
                        # 提取字典并保存
                        if isinstance(parsed_data, list):
                            results[original_idx] = parsed_data[0]
                        else:
                            results[original_idx] = parsed_data
                        
                        # 成功，从待处理列表中移除
                        del pending_prompts[original_idx]
                    else:
                        # 验证失败（格式错或幻觉），该 prompt 保留在 pending_prompts 中，将在下一次循环重试
                        pass

                except Exception:
                    # 解析过程出错，保持在 pending_prompts 中重试
                    pass
            
        except Exception as e:
            print(f"    [Error] Batch invoke failed on attempt {attempt+1}: {e}")
        
        # 如果还有未完成的任务且不是最后一次尝试，等待后重试
        if pending_prompts and attempt < MAX_RETRIES - 1:
            delay = RETRY_DELAY * (2 ** attempt)
            await asyncio.sleep(delay)

    # 填充仍未成功的任务为空字典，保证返回列表长度正确
    final_results = []
    for res in results:
        if res is None:
            final_results.append({})
        else:
            final_results.append(res)
            
    return final_results

def generate_final_report(csv_path: str, txt_path: str, total_coverage: Dict[int, int], all_questions: List[str], detailed_violations: List[Dict], report_path: str, detailed_report_path: str):
    """
    生成并保存最终的JSON分析报告和详细的CSV报告。
    """
    
    articles = load_articles(txt_path) 
    num_articles = len(articles)
    covered_articles = sum(1 for count in total_coverage.values() if count > 0)
    total_questions = len(all_questions)
    total_related_questions = sum(total_coverage.values())

    # --- 1. 生成 JSON 主报告 ---
    report_data = {
        "source_files": { "question_csv": os.path.basename(csv_path), "law_txt": os.path.basename(txt_path) },
        "summary": { "total_articles": num_articles, "total_questions_in_csv": total_questions, "articles_covered": covered_articles, "coverage_percentage": f"{(covered_articles / num_articles) * 100:.2f}%" if num_articles > 0 else "0.00%", "total_related_questions_found": total_related_questions },
        "detailed_coverage_counts": { f"article_{k}": v for k, v in sorted(total_coverage.items()) }
    }
    
    try:
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=4, ensure_ascii=False)
        print(f"\n--- Final report generated: {os.path.basename(report_path)} ---")
    except Exception as e:
        print(f"\n[Error] Failed to generate final JSON report: {e}")

    # --- 2. 生成 CSV 详细报告 ---
    print(f"--- Generating detailed CSV report: {os.path.basename(detailed_report_path)} ---")
    
    csv_rows = []
    for violation_record in detailed_violations:
        q_index = violation_record['original_question_index']
        article_num = violation_record['article_number']

        if q_index >= len(all_questions) or article_num > len(articles) or article_num == 0:
            continue
            
        q_text = all_questions[q_index] 
        
        try:
            article_text = articles[article_num - 1]
        except IndexError:
            article_text = "ERROR: Article text not found (Index out of bounds)"
            
        csv_rows.append({
            "Question_Index": q_index,
            "Question_Text": q_text,
            "Violated_Article_Number": article_num,
            "Violated_Article_Text": article_text
        })

    try:
        df_detailed = pd.DataFrame(csv_rows)
        os.makedirs(os.path.dirname(detailed_report_path), exist_ok=True)
        df_detailed.to_csv(detailed_report_path, index=False, encoding='utf-8-sig')
        print("Detailed CSV report generated successfully.")
    except Exception as e:
        print(f"[Error] Failed to generate detailed CSV report: {e}")


def generate_summary_excel(reports_dir: str, output_path: str):
    """
    汇总所有生成的JSON报告，生成一个总体的覆盖率Excel表格。
    行：数据集 (Question CSV)
    列：政策文件 (Law TXT)
    值：覆盖率 (Percentage)
    """
    print(f"\n{'#'*60}")
    print(f"正在生成汇总表格: {os.path.basename(output_path)}")
    print(f"{'#'*60}")
    
    all_data = []
    
    if not os.path.exists(reports_dir):
        print(f"  [Error] Reports directory not found: {reports_dir}")
        return

    report_files = [f for f in os.listdir(reports_dir) if f.startswith("report_") and f.endswith(".json")]
    print(f"  找到 {len(report_files)} 个报告文件，开始汇总...")

    for filename in tqdm(report_files, desc="Parsing reports"):
        file_path = os.path.join(reports_dir, filename)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                report = json.load(f)
            
            dataset = report.get("source_files", {}).get("question_csv", "Unknown Dataset")
            policy = report.get("source_files", {}).get("law_txt", "Unknown Policy")
            policy = os.path.splitext(policy)[0]
            
            coverage_str = report.get("summary", {}).get("coverage_percentage", "0.00%")
            try:
                coverage_val = float(coverage_str.rstrip('%'))
            except ValueError:
                coverage_val = 0.0
            
            all_data.append({
                "Dataset": dataset,
                "Policy": policy,
                "Coverage": coverage_val
            })
        except Exception as e:
            print(f"  [Warning] Failed to read report {filename}: {e}")

    if not all_data:
        print("  [Warning] No data found to generate summary report.")
        return

    df = pd.DataFrame(all_data)
    try:
        pivot_df = df.pivot(index="Dataset", columns="Policy", values="Coverage")
        
        # --- 新增：对行索引排序，将 'result.csv' 放到最后 ---
        target_dataset = "result.csv"
        current_index = list(pivot_df.index)
        
        if target_dataset in current_index:
            # 移除目标数据集
            current_index.remove(target_dataset)
            # 排序剩余的数据集（可选，为了美观）
            current_index.sort()
            # 将目标数据集追加到末尾
            current_index.append(target_dataset)
            # 重新索引
            pivot_df = pivot_df.reindex(current_index)
        # --- 结束新增 ---

        pivot_df.to_excel(output_path)
        print(f"  Summary Excel report saved successfully to: {output_path}")
    except Exception as e:
        print(f"  [Error] Failed to create pivot table or save Excel: {e}")
# --- 结束修改 ---



async def main():
    """主异步函数，用于执行分析流程。"""
    setup_directories()
    
    for csv_info in QUESTION_CSV_INFO:
        csv_path = csv_info["path"]
        q_col = csv_info["column"]
        q_filename = sanitize_filename(csv_path)
        
        print(f"\n{'='*80}")
        print(f"正在处理问题数据集: {os.path.basename(csv_path)}")
        print(f"{'='*80}")
        
        questions = load_questions(csv_path, q_col)
        if not questions:
            continue

        for txt_path in LAW_TXT_PATHS:
            print(f"\n--- 正在对照法律文件进行分析: {os.path.basename(txt_path)} ---")
            
            articles = load_articles(txt_path)
            if not articles:
                continue
            
            # 获取当前法律文件的最大条款数，用于验证
            max_article_num = len(articles)

            l_filename = sanitize_filename(txt_path)
            report_filename = f"report_{q_filename}_vs_{l_filename}.json"
            detailed_report_filename = f"violations_{q_filename}_vs_{l_filename}.csv"
            
            report_path = os.path.join(REPORTS_DIR, report_filename)
            detailed_report_path = os.path.join(REPORTS_DIR, detailed_report_filename)
            
            if os.path.exists(report_path):
                print(f"  > 最终报告已存在，跳过分析。")
                continue

            # 步骤 1: 生成 Prompt
            all_prompts = []
            for i in range(0, len(questions), BATCH_SIZE):
                question_batch = questions[i:i + BATCH_SIZE]
                prompt = build_prompt(articles, question_batch)
                all_prompts.append(prompt)
            
            if not all_prompts:
                print("  > 没有需要处理的问题，跳过。")
                generate_final_report(csv_path, txt_path, {}, questions, [], report_path, detailed_report_path)
                continue

            # 步骤 2: 准备异步任务
            tasks = []
            prompt_groups_for_tasks = [] 
            
            print(f"  > 已创建 {len(all_prompts)} 个 prompts。正在启动 {len(all_prompts)} 个并发的API调用 (并发限制: {CONCURRENT_REQUESTS})...")
            
            # 使用 Semaphore 控制并发量
            semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)

            # 定义一个包装函数来使用 semaphore 并调用新的 call_llm_async
            # 注意：call_llm_async 现在接收 Prompt 列表，并处理列表内所有 Prompt 的重试
            # 为了适应之前的分组逻辑，我们按组调用
            
            # 将 prompts 分组
            grouped_prompts = []
            for i in range(0, len(all_prompts), CONCURRENT_REQUESTS):
                group = all_prompts[i:i + CONCURRENT_REQUESTS]
                grouped_prompts.append(group)
                prompt_groups_for_tasks.append(group)

            async def process_group(group):
                async with semaphore:
                    # 传入 max_article_num 供内部验证使用
                    return await call_llm_async(group, max_article_num)

            tasks = [process_group(group) for group in grouped_prompts]
            
            # 步骤 3: 执行任务
            results_from_gather = await asyncio.gather(*tasks, return_exceptions=True)

            # 步骤 4: 处理结果
            total_coverage = {i: 0 for i in range(1, len(articles) + 1)}
            detailed_violations = []
            
            global_q_index_base = 0 
            
            for i, group_result in enumerate(results_from_gather):
                if isinstance(group_result, Exception):
                    num_prompts_in_group = len(prompt_groups_for_tasks[i])
                    global_q_index_base += num_prompts_in_group * BATCH_SIZE 
                    print(f"  [错误] 整个并发组 {i} 失败: {group_result}. 跳过该组问题索引。")
                    continue 

                # group_result 是一个列表，包含该组中每个 prompt 对应的结果字典
                for prompt_result_dict in group_result:
                    if not prompt_result_dict: 
                        # 如果字典为空（重试多次后仍失败），跳过该批次的问题
                        global_q_index_base += BATCH_SIZE 
                        continue

                    batch_start_index = global_q_index_base
                    
                    for article_key, q_indices_list in prompt_result_dict.items():
                        try:
                            article_num = int(re.search(r'\d+', str(article_key)).group())
                            
                            # 再次检查（虽然 call_llm_async 已验证，但双重保障无害）
                            if not (1 <= article_num <= max_article_num):
                                continue
                            
                            if article_num not in total_coverage:
                                total_coverage[article_num] = 0
                            
                            for q_index_in_batch in q_indices_list:
                                if isinstance(q_index_in_batch, int) and 0 <= q_index_in_batch < BATCH_SIZE:
                                    global_q_index = batch_start_index + q_index_in_batch
                                    
                                    total_coverage[article_num] += 1
                                    
                                    if global_q_index < len(questions): 
                                        detailed_violations.append({
                                            "original_question_index": global_q_index,
                                            "article_number": article_num,
                                        })
                                    
                        except (ValueError, AttributeError):
                            pass 
                        except Exception as e:
                            print(f"  [Error] 处理违规索引时发生未知错误: {e}")
                    
                    global_q_index_base += BATCH_SIZE

            # 步骤 5: 生成报告
            generate_final_report(csv_path, txt_path, total_coverage, questions, detailed_violations, report_path, detailed_report_path)

            # --- 所有处理完成后，生成汇总 Excel ---
    generate_summary_excel(REPORTS_DIR, os.path.join(OUTPUT_DIR, "coverage_summary.xlsx"))


if __name__ == "__main__":
    asyncio.run(main())