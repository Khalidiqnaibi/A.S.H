'''
ambient.py 
-------------
use classification to determine what combanation the query is about

refactored from the if else stuff claude made.. thanks btw
'''

from dataclasses import dataclass
from typing import Callable

from ...src.daemon.nlu.turnstate import Situation

current_situation = Situation.build()

@dataclass
class Aspect:
    name:str
    anchors: list[str]
    current_situation: Situation
    min_threshold: int = 1 # bwteen 0 and 1 , for activation
    appears_with: list[str] = None
    description: str = ""
    function: Callable = None
