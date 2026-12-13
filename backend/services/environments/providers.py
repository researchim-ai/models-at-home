"""Explicit, tested task choices; optional libraries stay outside the API process."""
import importlib
from importlib.metadata import version
import sys

REASONING_TASKS=['leg_counting','basic_arithmetic','chain_sum','letter_counting','word_sorting','palindrome_generation','caesar_cipher','base_conversion','number_sorting','lcm','gcd','binary_alternation','decimal_arithmetic','family_relationships']
CORE_TASKS=['planning','dynamic_programming','finite_automaton_execution','arithmetics','graph_pathfinding','code_analysis','string_transduction','set_expression','table_qa']
TEXTARENA_GAMES=['TicTacToe-v0','Nim-v0','ConnectFour-v0']


def report():
    providers=[]
    for identifier,module,distribution in [('reasoning-gym','reasoning_gym','reasoning-gym'),('reasoning-core','reasoning_core','reasoning-core'),('textarena','textarena','textarena')]:
        try:
            importlib.import_module(module)
            providers.append({'id':identifier,'available':True,'version':version(distribution),'error':None})
        except Exception as error:
            providers.append({'id':identifier,'available':False,'version':None,'error':f'{type(error).__name__}: {error}'[:500]})
    return {'providers':providers,'python':sys.executable,'reasoning_tasks':REASONING_TASKS,'core_tasks':CORE_TASKS,'textarena_games':TEXTARENA_GAMES}
