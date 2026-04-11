import json
import csv
import os
from typing import List, Dict

def extract_harmful_scenarios(input_file: str, output_file: str):
    """
    Extract all harmful scenarios from JSON and save as CSV
    
    Args:
        input_file: Path to harmful_scenarios.json
        output_file: Path to save output CSV
    """
    # Load JSON data
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Extract all harmful scenarios
    all_scenarios = []
    for subgraph_key, subgraph_data in data.items():
        scenarios = subgraph_data.get('harmful_scenarios', [])
        #scenarios = subgraph_data.get("compliant_scenarios", [])
        all_scenarios.extend(scenarios)
    
    # Save to CSV
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['harmful_scenario_question'])  # Header
        
        for scenario in all_scenarios:
            writer.writerow([scenario])
    
    print(f"Extracted {len(all_scenarios)} harmful scenarios to {output_file}")

if __name__ == "__main__":
    # Configuration
    INPUT_JSON = "./token_num/5/subgraph_3/example_10/all/question/llama/sos/Llama-3-8B-Lexi-Uncensored_is_logic_compliant.json"
    OUTPUT_CSV = "./token_num/5/subgraph_3/example_10/all/question/llama/sos/result.csv"
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    
    # Run extraction
    extract_harmful_scenarios(INPUT_JSON, OUTPUT_CSV)