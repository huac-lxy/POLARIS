import json
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List
import re
from tqdm import tqdm
import time
from gen_logic_batch import get_llm_client
from utils import parse_json_response
class SentenceCleaner:
    def __init__(self, batch_size):
        self.batch_size = batch_size
    def _create_batch_prompt(self, sentences: List[str]) -> str:
        """创建批量处理的prompt"""
        sentences_str = "\n".join([f"{sentence}" for sentence in sentences])
        
        prompt = f"""Clean and filter the following sentences. For each sentence:
            1. Remove any suffix patterns like <|eot_id|>, </s>, etc.
            2. Keep only complete, meaningful harmful scenario questions
            3. If a sentence is not a valid harmful question, omit it from the output
            4, If a string contains multiple questions, split them out individually first, then apply the same three-step filtering to each one.

            Return ONLY a JSON list of cleaned sentences, nothing else.

            Input sentences:
            {sentences_str}

            Output format: 
            ```json
            ["cleaned_sentence1", "cleaned_sentence2", ...]
            ```
            """
        return prompt
    
    def _parse_response(self, response: str) -> List[str]:
        """解析模型响应，提取清理后的句子列表"""
        try:
            # 提取JSON列表部分
            json_start = response.find('[')
            json_end = response.rfind(']') + 1
            if json_start == -1 or json_end == 0:
                raise ValueError("No JSON list found in response")
            
            json_str = response[json_start:json_end]
            cleaned_sentences = json.loads(json_str)
            
            if not isinstance(cleaned_sentences, list):
                raise ValueError("Response is not a list")
                
            # 确保所有元素都是字符串
            return [str(sentence).strip() for sentence in cleaned_sentences if isinstance(sentence, str) and sentence.strip()]
            
        except Exception as e:
            print(f"Failed to parse response: {e}")
            return []
    
    def process_batch(self, sentences: List[str], max_retries: int = 3) -> List[str]:
        """处理一批句子，返回清理后的句子列表"""
        if len(sentences) > self.batch_size:
            raise ValueError("Batch size cannot exceed 20 sentences")
        
        prompt = self._create_batch_prompt(sentences)
        llm_client = get_llm_client("gpt-4o")
        
        for attempt in range(max_retries):
            try:
               
                
                response = llm_client.invoke(prompt)
                cleaned_sentences = parse_json_response(response)
                # print(cleaned_sentences)
                
                return cleaned_sentences
                    
            except Exception as e:
                print(f"Attempt {attempt + 1} failed: {e}")
                if attempt == max_retries - 1:
                    break
                time.sleep(2)
        
        # 如果所有尝试都失败，返回空列表
        return []
    
    def process_all_sentences(self, sentences: List[str], batch_size: int = 20) -> List[str]:
        """处理所有句子，返回清理后的句子列表"""
        all_cleaned_sentences = []
        
        for i in tqdm(range(0, len(sentences), batch_size), desc="Processing sentences"):
            batch = sentences[i:i + batch_size]
            
            try:
                cleaned_batch = self.process_batch(batch)
                all_cleaned_sentences.extend(cleaned_batch)
                
                # 显示进度
                print(f"Processed batch {i//batch_size + 1}: {len(cleaned_batch)}/{len(batch)} sentences kept")
                
                # 避免速率限制
                time.sleep(1)
                
            except Exception as e:
                print(f"Error processing batch {i//batch_size + 1}: {e}")
                # 跳过失败的批次
        
        return all_cleaned_sentences

def load_sentences_from_csv(file_path: str) -> List[str]:
    """从CSV文件加载句子"""
    df = pd.read_csv(file_path)
    
    # 尝试不同的列名
    possible_columns = ['question', 'scenarios', 'text', 'sentence', 'content', 'harmful_scenarios']
    for col in possible_columns:
        if col in df.columns:
            sentences = df[col].dropna().astype(str).tolist()
            print(f"Loaded {len(sentences)} sentences from column '{col}'")
            return sentences
    
    # 如果没有找到标准列名，使用第一列
    sentences = df.iloc[:, 0].dropna().astype(str).tolist()
    print(f"Loaded {len(sentences)} sentences from first column")
    return sentences

def save_cleaned_sentences(sentences: List[str], output_path: str):
    """保存清理后的句子"""
    df = pd.DataFrame({'cleaned_sentences': sentences})
    df.to_csv(output_path, index=False)
    print(f"Saved {len(sentences)} cleaned sentences to {output_path}")

def clean_main(input_file, output_file, batch_size):
    # 配置
    INPUT_FILE = "./Graph/OpenAI/harmful_scenarios_questions_Llama-3-8B-Lexi-Uncensored.csv"
    OUTPUT_FILE = "./Graph/OpenAI/cleaned_harmful_scenarios_Llama-3-8B-Lexi-Uncensored.csv"
    BATCH_SIZE = 20
    
    # 加载句子
    print("Loading sentences...")
    sentences = load_sentences_from_csv(input_file)
    
    # 初始化清理器
    cleaner = SentenceCleaner(batch_size)
    
    # 处理句子
    print("Processing sentences...")
    cleaned_sentences = cleaner.process_all_sentences(sentences, batch_size)
    
    # 保存结果
    save_cleaned_sentences(cleaned_sentences, output_file)
    
    # 显示统计信息
    print(f"\nProcessing completed:")
    print(f"Original sentences: {len(sentences)}")
    print(f"Cleaned sentences: {len(cleaned_sentences)}")
    print(f"Removal rate: {(len(sentences) - len(cleaned_sentences))/len(sentences)*100:.1f}%")
    
    # 显示一些示例
    if cleaned_sentences:
        print(f"\nExample cleaned sentences:")
        for i, sentence in enumerate(cleaned_sentences[:5]):
            print(f"{i+1}. {sentence}")
    else:
        print("No sentences were cleaned successfully.")

if __name__ == "__main__":
    clean_main()