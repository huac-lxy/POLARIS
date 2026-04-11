

# POLARIS

POLARIS is a research-grade framework designed to formalize natural language safety policies into logical constraints and automatically generate complex violation scenarios. By leveraging Large Language Models (LLMs), First-Order Logic (FOL), and graph theory, the project automates the evaluation of model compliance with specific safety specifications.

### 1. Prerequisites

Ensure all dependencies are installed and the necessary NLTK resource is downloaded:

```
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"
```

### 2. Running the Pipeline

Run the `main.py` script using the `-m` module flag from the project root. You must specify the model name and the generation temperature:

Bash

```
# Basic usage
python -m main --model_name "XXX" --temperature XXX

# Advanced usage with specific device and example ID
python -m main --model_name "XXX" --temperature XX --device "cuda:XX" --example_num XX
```



##  Important Notes

- **Generation Stability**: Since the intermediate processes rely heavily on Large Language Models, the outputs are inherently stochastic (non-deterministic).
- **Interruption Handling**: Due to the complexity of model generation and potential API/inference timeouts, the process may occasionally be interrupted.