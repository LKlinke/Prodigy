from abc import ABC, abstractmethod
from typing import Tuple, Optional, List, Dict

import sympy

from prodigy.distribution import GeneratingFunction


class Solver(ABC):

    @abstractmethod
    def solve(self, f: GeneratingFunction, g: GeneratingFunction
              ) -> Tuple[Optional[bool], List[Dict[sympy.Expr, sympy.Expr]]]:
        ...
