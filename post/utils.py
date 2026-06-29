import re

def extract_solution(text, context):
    blocks = text.split("Problem:\n")
    block = blocks[context + 1]
    return block.split("Solution:\n")[1]

def extract_answer(text: str) -> str:
    match = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text, re.MULTILINE)
    #match = re.search(r"^####\s*(.+)$", text, re.MULTILINE)
    if match:
        return match.group(1)
    return ""

def solution_is_valid(solution):
    if solution is None:
        return False
    
    # check if solution contains reasoning steps (5/747 failed)
    if re.match(r"\s*####", solution) is not None:
        return False
    
    # check if solution contains answer and answer isn't a positive integer (126/747 failed)
    answer = extract_answer(solution)
    if answer is None or not re.fullmatch(r"[1-9]\d*", answer.strip()):
        return False
    
    return True

def remove_brackets(text: str) -> str:
    return re.sub(r"<<.*?>>", "", text)

def log(message, path):
    with open(path, 'a') as f:
        f.write(message)

def clear_log(path):
    with open(path, 'w') as f:
        f.write("")