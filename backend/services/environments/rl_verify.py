"""Bounded answer checks. No eval, subprocesses, imported checker code or symbolic execution."""
import ast
from collections import Counter
from fractions import Fraction
import json
import re
from .rl_tasks import boxed


def final_answer(completion):
    if not isinstance(completion,str) or len(completion)>32000:return None
    match=re.findall(r'<answer>(.*?)</answer>',completion,re.S)
    if match:return match[-1].strip()
    result=boxed(completion)
    if result is not None:return result.strip()
    try:
        value=json.loads(completion)
        if isinstance(value,dict) and isinstance(value.get('answer'),(str,int,float)):return str(value['answer'])
    except ValueError:pass
    match=re.findall(r'(?:^|\n)\s*(?:Final [Aa]nswer|Answer):\s*(.+)',completion)
    if match:return match[-1].strip()
    # A bare short answer is accepted; a long rationale requires explicit answer boundaries.
    return completion.strip() if len(completion.strip())<=200 and '\n' not in completion.strip() else None


def clean(value):
    result=str(value).strip().strip('$').replace('\\left','').replace('\\right','').replace('\\dfrac','\\frac')
    return re.sub(r'\s+',' ',result).strip()


def arithmetic(value, countdown=False):
    if not isinstance(value,str) or len(value)>512:raise ValueError('Arithmetic answer exceeds the parser bound')
    value=clean(value)
    for _ in range(8):
        new=re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}',r'((\1)/(\2))',value)
        if new==value:break
        value=new
    if countdown and re.search(r'[^0-9+*/()\-\s]',value):raise ValueError('Countdown allows only numbers and + - * / parentheses')
    tree=ast.parse(value,mode='eval')
    if len(list(ast.walk(tree)))>100:raise ValueError('Arithmetic expression too complex')
    numbers=[]
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            token=ast.get_source_segment(value,node)
            if token is None or len(token)>100 or not re.fullmatch(r'\d+(?:\.\d+)?',token):raise ValueError('Use bounded decimal literals')
            if countdown and (type(node.value) is not int or node.value<=0):raise ValueError('Countdown uses positive integer operands')
            numbers.append(node.value);return Fraction(token)
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
            if countdown:raise ValueError('Use subtraction rather than introducing signed operands')
            result=visit(node.operand);return -result if isinstance(node.op,ast.USub) else result
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
            left,right=visit(node.left),visit(node.right)
            result=left+right if isinstance(node.op,ast.Add) else left-right if isinstance(node.op,ast.Sub) else left*right if isinstance(node.op,ast.Mult) else left/right
            if len(str(abs(result.numerator)))>300 or len(str(result.denominator))>300:raise ValueError('Arithmetic result exceeds bounds')
            return result
        raise ValueError('Only bounded arithmetic is supported')
    return visit(tree.body),numbers


def score(task,completion):
    spec=task.get('task_spec') or {};kind=spec.get('verifier','external');reference=spec.get('reference')
    if kind=='external':return None,'external_verifier_required'
    answer=final_answer(completion)
    if answer is None:return 0.0,'missing_final_answer'
    if kind=='countdown':
        try:
            value,nums=arithmetic(answer,True)
            return float(Counter(nums)==Counter(spec['nums']) and value==spec['target']),'countdown_exact_arithmetic'
        except (ValueError,SyntaxError,ZeroDivisionError,KeyError,OverflowError):return 0.0,'countdown_invalid_expression'
    references=reference if isinstance(reference,list) else [reference]
    if not references or any(value is None for value in references):return None,'reference_unavailable'
    if kind=='exact_text':return float(any(answer==str(value) for value in references)),'exact_text'
    if kind=='exact_label':return float(any(answer.strip().casefold()==str(value).strip().casefold() for value in references)),'exact_label'
    if kind=='final_answer':
        for value in references:
            if clean(answer)==clean(value):return 1.0,'normalized_final_answer_exact'
            try:
                if arithmetic(answer)[0]==arithmetic(str(value))[0]:return 1.0,'bounded_rational_equivalence'
            except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):pass
        return 0.0,'normalized_final_answer_mismatch_not_symbolic_proof'
    return None,'unknown_verifier'
