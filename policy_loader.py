import logging

def load_regulation_text(filepath):
    # txt file
    logging.info(f"Loading regulation text from: {filepath}")
    # print("1111111111111111111111111111111111111111")
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()
    
    '''
    try:
        logging.info(f"Loading regulation text from: {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            # 读取所有行，去除每行末尾的空白字符，过滤掉空行
            lines = [line.strip() for line in f.readlines() if line.strip()]
        return lines
    except Exception as e:
        logging.error(f"Error loading regulation text: {e}")
        return []
    '''