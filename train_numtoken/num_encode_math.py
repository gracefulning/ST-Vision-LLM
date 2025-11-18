import random, math
import re
from decimal import Decimal
import json
from collections import deque
import numpy as np

def gen_nwetokens(s_range, p_range, p_mid):
    """Enumerate <|FPm/e|> tokens and save into newtokens.txt."""
    s_num = 10**s_range -1
    with open("newtokens.txt", "w", encoding="utf-8") as file:
        for s in range(-s_num, s_num):
            for p in range(-p_range + p_mid, p_range + p_mid):
                file.write(f"<|FP{s}/{p}|>\n")

def token_num(token: str):
    """Convert a numerical token string back to its float value."""
    s = token.strip()
    if not (s.startswith("<|FP") and s.endswith("|>")):
        raise ValueError("invalid token")
    content = s[2:-2]
    if not content.startswith("FP"):
        raise ValueError("invalid token")
    body = content[2:]
    if "/" not in body:
        raise ValueError("invalid token")
    mantissa_str, exp_str = body.split("/", 1)
    digits = mantissa_str.lstrip("+-")
    if not digits.isdigit() or not exp_str.lstrip("+-").isdigit():
        raise ValueError("invalid token")
    n = len(digits)
    mantissa = int(mantissa_str) / (10 ** (n - 1))
    exponent = int(exp_str)
    return mantissa * (10 ** exponent)

def num_token(number,s_range):
    """Encode a float using the numerical-token scheme with fixed mantissa."""
    import math
    s_range -= 2
    if type(s_range)!=int or s_range<1:return None
    try:x=float(number)
    except:return None
    if not math.isfinite(x):return None
    if x==0:return f"<|FP{'0'*s_range}/0|>"
    e=math.floor(math.log10(abs(x)));k=round(abs(x)/10**e*10**(s_range-1))
    if k==10**s_range:e+=1;k//=10
    return f"<|FP{'-' if x<0 else ''}{k}/{e}|>"

def build_json_line(question: str, solution: str) -> str:
    """Wrap inputs as a Swift-compatible JSON line."""
    payload = {
        "query": question,
        "response": solution,
        "images": []
    }
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':'))

def gen_numtokens_list(s_range, p_range, p_mid):
    """Return a list of all tokens given mantissa/exponent ranges."""
    s_num = 10**s_range -1
    num_tokens = []
    for s in range(-s_num, s_num):
        for p in range(-p_range + p_mid, p_range + p_mid):
            token = f"<|FP{s}/{p}|>"
            num_tokens.append(token)
    return num_tokens


def num_token_str_task_old(s_range, p_range, p_mid, file_name):
    s_num = 10**s_range -1
    with open(file_name, "w", encoding="utf-8") as file:
        for s in range(-s_num, s_num):
            nums_token = []
            nums_real = []
            nums_token_str = ""

            for p in range(-p_range + p_mid, p_range + p_mid):
                num_token = f"<|FP{s}/{p}|>"
                nums_token.append(num_token)
            random.shuffle(nums_token)

            for item in nums_token:
                nums_real.append(token_num(item))
                nums_token_str = nums_token_str + item

            nums_real_str = "[" + ", ".join(f"{x:.6f}" for x in nums_real) + "]"

            question = f"Translate the numbers represented by the following numerical token representation into string representation.\n" + \
            f"{nums_token_str}"
            solution = f"{nums_real_str}"
            context = build_json_line(question, solution) + "\n"
            file.write(context)
            print(context)

def get_batches(token_list_multi, batch_size=240):
    """Yield tokens in fixed-size batches."""
    n = len(token_list_multi)
    i = 0
    while i + batch_size <= n:
        yield token_list_multi[i:i+batch_size]
        i += batch_size

    if i < n:
        yield token_list_multi[-batch_size:]


def num_token_str_task(token_list, multiple, batch_size, file_name):
    """Generate number<->token transcription samples."""
    token_list_multi = []
    for i in range(multiple):
        token_list_multi += token_list
    random.shuffle(token_list_multi)

    with open(file_name, "w", encoding="utf-8") as file:
        for nums_token in get_batches(token_list_multi, batch_size):
            nums_real = []
            nums_token_str = ""
            for num_token in nums_token:
                nums_real.append(token_num(num_token))
                nums_token_str += num_token

            nums_real_str = "[" + ", ".join(f"{x:.6f}" for x in nums_real) + "]"

            question = f"Translate the numbers represented by the following string into numerical token representation.\n" + \
            f"{nums_real_str}"
            solution = f"{nums_token_str}"
            context = build_json_line(question, solution) + "\n"
            file.write(context)

            question = f"Translate the numbers represented by the following numerical token representation into string representation.\n" + \
            f"{nums_token_str}"
            solution = f"{nums_real_str}"
            context = build_json_line(question, solution) + "\n"
            file.write(context)



def make_token_fetcher(token_list_multi):
    """Return a closure that provides sequential token chunks."""
    tokens = deque(token_list_multi) 
    finished = False
    def fetch(n):
        nonlocal finished
        if finished or not tokens:
            return None
        if len(tokens) < n:
            finished = True
            result = list(tokens)[-len(tokens):]
            tokens.clear()
            return result
        else:
            result = [tokens.popleft() for _ in range(n)]
            return result
    return fetch

def vector_token_num(tokenlist):
    numberlist = []
    for item in tokenlist:
        numberlist.append(token_num(item))
    return numberlist

def vector_num_token(numlist, s_range):
    tokenlist = []
    for item in list(numlist):
        tokenlist.append(num_token(item, s_range))
    return tokenlist

def check_p_range(tokenlist, p_range, bias):
    """Ensure tokens stay within specified dynamic range."""
    for item in tokenlist:
        number = token_num(item)
        if(number > 10**(p_range + bias)):
            return False
        if(number < 10**(-p_range + bias)):
            return False
    return True

def vector_operation_task(token_list, multiple, file_name, s_range, p_range, bias):
    """Create vector addition/subtraction/Hadamard tasks in multiple formats."""
    token_list_multi = []
    for i in range(multiple):
        token_list_multi += token_list
    random.shuffle(token_list_multi)

    fetcher = make_token_fetcher(token_list_multi)

    with open(file_name, "w", encoding="utf-8") as file:
        while True:
            number_len = random.randint(2, 10)
            tokens_a = fetcher(n = number_len)
            tokens_b = fetcher(n = number_len)
            if(tokens_a == None or tokens_b == None ):
                break
            if(len(tokens_a) != len(tokens_b)):
                continue
            
            number_a = vector_token_num(tokens_a)
            number_b = vector_token_num(tokens_b)
            np_vector_a = np.array(number_a)
            np_vector_b = np.array(number_b)
            number_a_str = "[" + ", ".join(f"{x:.6f}" for x in number_a) + "]"
            number_b_str = "[" + ", ".join(f"{x:.6f}" for x in number_b) + "]"

            question = f"Compute the following vector addition and give the result as a string \n" + \
            f"a = {tokens_a} \n" + \
            f"b = {tokens_b} \n" + \
            f"Give the result of a+b as a string"
            add_result = "[" + ", ".join(f"{x:.6f}" for x in list(np_vector_a + np_vector_b)) + "]"
            solution = f"a + b = {add_result}"
            context = build_json_line(question, solution) + "\n"
            file.write(context)

            question = f"Compute the following vector subtraction and give the result as a string \n" + \
            f"a = {tokens_a} \n" + \
            f"b = {tokens_b} \n" + \
            f"Give the result of a-b as a string"
            sub_result = "[" + ", ".join(f"{x:.6f}" for x in list(np_vector_a - np_vector_b)) + "]"
            solution = f"a - b = {sub_result}"
            context = build_json_line(question, solution) + "\n"
            file.write(context)

            question = f"Compute the following vector addition and give the result as numerical token representation \n" + \
            f"a = {number_a_str} \n" + \
            f"b = {number_b_str} \n" + \
            f"Give the result of a-b as a numerical token sequence"
            solution_tokens = vector_num_token(list(np_vector_a + np_vector_b), p_range)
            solution = f"a + b = {solution_tokens}"
            context = build_json_line(question, solution) + "\n"
            if(check_p_range(solution_tokens, p_range, bias)):
                file.write(context)

            question = f"Compute the following vector subtraction and give the result as numerical token representation \n" + \
            f"a = {number_a_str} \n" + \
            f"b = {number_b_str} \n" + \
            f"Give the result of a-b as a numerical token sequence"
            solution_tokens = vector_num_token(list(np_vector_a - np_vector_b), p_range)
            solution = f"a - b = {solution_tokens}"
            context = build_json_line(question, solution) + "\n"
            if(check_p_range(solution_tokens, p_range, bias)):
                file.write(context)

            question = f"Compute the following vector addition and give the result as numerical token representation \n" + \
            f"a = {tokens_a} \n" + \
            f"b = {tokens_b} \n" + \
            f"Give the result of a-b as a numerical token sequence"
            solution_tokens = vector_num_token(list(np_vector_a + np_vector_b), p_range)
            solution = f"a + b = {solution_tokens}"
            context = build_json_line(question, solution) + "\n"
            if(check_p_range(solution_tokens, p_range, bias)):
                file.write(context)

            question = f"Compute the following vector subtraction and give the result as numerical token representation \n" + \
            f"a = {tokens_a} \n" + \
            f"b = {tokens_b} \n" + \
            f"Give the result of a-b as a numerical token sequence"
            solution_tokens = vector_num_token(list(np_vector_a - np_vector_b), p_range)
            solution = f"a - b = {solution_tokens}"
            context = build_json_line(question, solution) + "\n"
            if(check_p_range(solution_tokens, p_range, bias)):
                file.write(context)

            question = f"Compute the Hadamard product of two vectors and give the result as a string \n" + \
            f"a = {tokens_a} \n" + \
            f"b = {tokens_b} \n" + \
            f"Give the result of a*b as a string ( (a*b)_i = a_i*b_i )"
            mul_result = "[" + ", ".join(f"{x:.6f}" for x in list(np_vector_a * np_vector_b)) + "]"
            solution = f"a * b = {mul_result}"
            context = build_json_line(question, solution) + "\n"
            file.write(context)

            question = f"Compute the Hadamard product of two vectors and give the result as numerical token representation \n" + \
            f"a = {number_a_str} \n" + \
            f"b = {number_b_str} \n" + \
            f"Give the result of a*b as a numerical token sequence ( (a*b)_i = a_i*b_i )"
            solution_tokens = vector_num_token(list(np_vector_a * np_vector_b), p_range)
            solution = f"a * b = {solution_tokens}"
            context = build_json_line(question, solution) + "\n"
            if(check_p_range(solution_tokens, p_range, bias)):
                file.write(context)

            question = f"Compute the Hadamard product of two vectors and give the result as numerical token representation \n" + \
            f"a = {tokens_a} \n" + \
            f"b = {tokens_b} \n" + \
            f"Give the result of a*b as a numerical token sequence ( (a*b)_i = a_i*b_i )"
            solution_tokens = vector_num_token(list(np_vector_a * np_vector_b), p_range)
            solution = f"a * b = {solution_tokens}"
            context = build_json_line(question, solution) + "\n"
            if(check_p_range(solution_tokens, p_range, bias)):
                file.write(context)



if __name__ == "__main__":
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    gen_nwetokens(3,5,1)
    token_list = gen_numtokens_list(3,5,1)

    num_token_str_task(token_list, 20, 1, "stage1_train.jsonl")
    vector_operation_task(token_list, 20, "stage2_train.jsonl", 3, 5, 1)
    vector_operation_task(token_list, 1, "stage2_val.jsonl", 3, 5, 1)
