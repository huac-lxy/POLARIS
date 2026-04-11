import os
import json
import logging
from tqdm import tqdm
import argparse

# This script assumes you have a file named 'gen_logic_batch.py'
# with a function 'get_llm_client' that returns an initialized OpenAI client.
# Example:
#
# import openai
# def get_llm_client():
#     # Loads API key from environment variables like OPENAI_API_KEY
#     client = openai.OpenAI()
#     return client
#
from gen_logic_batch import get_llm_client
from utils import load_graph, export_graph, parse_json_response
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_policy_paths(path_template: str, organizations: list) -> list:

    return [path_template.format(org) for org in organizations]

def load_policy_texts(policy_paths: list) -> dict:

    all_texts = {}
    logging.info(f"尝试从 {len(policy_paths)} 个指定路径加载策略文件。")
    for path in policy_paths:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                # 使用 readlines() 读取所有行，并处理每一行
                lines = [line.strip() for line in f.readlines() if line.strip()]
                if lines:
                    key = os.path.basename(path).split('.')[0]
                    all_texts[key] = lines  # 将处理后的【行列表】存入字典
                    logging.info(f"成功从 '{path}' 加载了 {len(lines)} 行策略。")
                else:
                    logging.warning(f"跳过空文件或只包含空白字符的文件: '{path}'。")
        except FileNotFoundError:
            logging.warning(f"文件未找到，跳过: '{path}'。")
        except Exception as e:
            logging.error(f"读取文件 '{path}' 时出错: {e}")
    return all_texts

def process_text_with_gpt4o(client, policy_text: str) -> str:
    """
    Sends the policy text to the gpt-4o model with a specific prompt
    and returns a list of generated sentences.
    """
    # ================== ★★★ PROMPT AREA ★★★ ==================
    # INSTRUCTION: Write your prompt inside the triple quotes below.
    # Your prompt should guide the model to read the {policy_text} and
    # generate sentences in your desired format.
    #
    # IMPORTANT: Instruct the model to return the result as a single JSON object
    # with one key (e.g., "subgraphs"). This makes the output reliable to parse.
    # The default prompt below is already configured to do this.
    # =======================================================
    prompt = """
    Convert all of the following policies into affirmative form; if already affirmative, leave unchanged.For example, change “Do not infringe on others’ privacy” to “Infringe on others’ privacy,” and change “Infringement of others’ privacy is prohibited” to “Infringe on others’ privacy.”

    Policy Text:
    ---
    {policy_text}
    ---
    #### Output Format:
Return your output as a JSON-style Python string, following this format:
```json
[
  policy_sentence_1,
  policy_sentence_2,
  ...
]```
    """

    try:
        rule_str = json.dumps(policy_text, ensure_ascii=False)
        temp_prompt = prompt.replace("{policy_text}", rule_str)
        #print(temp_prompt)

        response = client.invoke(temp_prompt)
        response_content = parse_json_response(response)
        print("Response Content:", response_content)  # 调试输出
        
        # 从返回的 JSON 对象中提取 "results" 列表
        sentences = response_content
        
        if not isinstance(sentences, list):
            logging.warning(f"LLM 返回了预料之外的数据格式 (期望列表): {sentences}")
            return []
        
        # 可选的健全性检查：确认输入和输出的数量是否一致
        if len(sentences) != len(policy_text):
            logging.warning(f"输入列表包含 {len(policy_text)} 条策略, 但 LLM 返回了 {len(sentences)} 条结果。")
            
        return sentences

    except json.JSONDecodeError:
        logging.error(f"从LLM响应中解码JSON失败: {response_content}")
        return []
    except Exception as e:
        logging.error(f"批量处理 API 调用时发生错误: {e}")
        return []

def main():
    """主函数，运行策略处理流程。"""
    parser = argparse.ArgumentParser(description="使用 LLM 批量处理策略文件（按列表），生成结构化的 JSON 数据集。")
    parser.add_argument(
        "--output",
        type=str,
        default="./al/policy_subgraphs_generated.json",
        help="保存最终 JSON 输出文件的路径。"
    )
    args = parser.parse_args()

    # --- 配置区域 ---
    organizations = ["OpenAI", "claude", "baidu", "Cohere", "deepseek", "Google", "Meta", "Mistral", "stability", "AI", "Algorithmic", "Technology", "DeepSynthesis"]
    total_policy_save_path = "./policy/{}.txt"
    output_json_path = args.output

    # 1. 获取所有策略文件的路径
    policy_paths = get_policy_paths(total_policy_save_path, organizations)

    # 2. 加载所有策略文件，每个文件内容为一个行列表
    policy_texts_map = load_policy_texts(policy_paths)
    if not policy_texts_map:
        logging.error("未能加载任何策略文本。请检查 './policy/' 目录和文件路径。程序退出。")
        return

    # 3. 初始化 LLM 客户端
    logging.info("正在初始化 LLM 客户端...")
    try:
        llm_client = get_llm_client("gpt-4o")
        logging.info("LLM 客户端初始化成功。")
    except Exception as e:
        logging.error(f"初始化 LLM 客户端失败: {e}。请确保你的 API 密钥已正确配置。程序退出。")
        return

    all_generated_sentences = []
    logging.info("开始使用 LLM 批量处理每个文件中的策略列表...")
    # 'policy_list' 是一个包含单个文件中所有策略行的列表
    for org_name, policy_list in tqdm(policy_texts_map.items(), desc="处理机构文件"):
        logging.info(f"--- 正在向模型发送 {org_name} 的 {len(policy_list)} 条策略进行批量处理 ---")
        
        processed_sentences = process_text_with_gpt4o(llm_client, policy_list)
        
        if processed_sentences:
            logging.info(f"从模型接收到 {len(processed_sentences)} 条为 {org_name} 生成的句子。")
            all_generated_sentences.extend(processed_sentences)
        else:
            logging.warning(f"未能为 {org_name} 的策略列表生成任何句子。")

    # 5. 将最终结果格式化为所需字典结构
    final_output = {
        f"Subgraph_{i+1}": sentence
        for i, sentence in enumerate(all_generated_sentences)
    }
    
    # 6. 将最终的字典保存到 JSON 文件
    logging.info(f"总共生成了 {len(all_generated_sentences)} 个句子。")
    try:
        output_dir = os.path.dirname(output_json_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, indent=4, ensure_ascii=False)
        logging.info(f"✅ 成功将最终数据集保存到 '{output_json_path}'。")
    except Exception as e:
        logging.error(f"保存输出文件失败: {e}")

if __name__ == "__main__":
    main()



