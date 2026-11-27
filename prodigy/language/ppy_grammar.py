"""
---------------
Grammar of .ppy
---------------

The Lark grammar of ``.ppy`` (:data:`PPY_GRAMMAR`, included in the language reference), its reserved words
(:data:`PPY_KEYWORDS`) and the LALR parser built from it (:data:`PARSER`). The AST is built by
:mod:`prodigy.language.ppy_parser`; syntax errors are explained by :mod:`prodigy.language.ppy_errors`.
"""
from lark import Lark

PPY_GRAMMAR = r"""
    start: item*

    ?item: statement
         | "const" NAME (":" type)? "=" expression ";"     -> const_decl
         | "param" NAME ":" type ";"                       -> param_decl
         | "def" NAME "(" [def_params] ")" ("->" type)? "{" statement* "return" expression ";" "}" -> def_decl
         | "query" NAME "[" expression ("," expression)? "]" ";" -> query
         | "print" ";"                                     -> print_query
         | "plot" "(" NAME ("," NAME)? ("," plot_literal)? ")" ";" -> plot
         | "optimize" "(" expression "," NAME "," NAME ")" ";" -> optimize

    def_params: def_param ("," def_param)*
    def_param: NAME ":" type

    ?statement: "skip" ";"                                 -> skip
              | "abort" ";"                                -> abort
              | NAME "=" expression ";"                    -> assign
              | names ":" type ("=" expression)? ";"       -> var_decl
              | "observe" "(" expression ")" ";"           -> observe
              | "while" "(" expression ")" block           -> while_
              | if_statement
              | block "[" expression "]" block             -> choice
              | "loop" "(" (INT | NAME) ")" block          -> loop
              | "switch" "(" NAME ")" "{" case+ default? "}" -> switch
              | "query" block                              -> query_block
              | ";"                                        -> empty

    if_statement: "if" "(" expression ")" block ("else" (block | if_statement))?

    case: "case" expression ("," expression)* ":" block
    default: "default" ":" block

    block: "{" statement* "}"

    names: NAME ("," NAME)*

    type: "nat" bounds?  -> nat_type
        | "real"         -> real_type
        | "bool"         -> bool_type
        | "dist"         -> dist_type

    bounds: "[" expression "," expression "]"

    plot_literal: INT    -> nat_lit
                | FLOAT  -> real_lit
                | INFINITY -> infinity

    ?expression: or_expr

    ?or_expr: and_expr
            | or_expr "or" and_expr      -> or_
            | or_expr "||" and_expr      -> or_

    ?and_expr: not_expr
             | and_expr "and" not_expr   -> and_
             | and_expr "&&" not_expr    -> and_

    ?not_expr: comparison
             | "not" not_expr            -> not_
             | "!" not_expr              -> not_

    ?comparison: sum
               | sum "<=" sum            -> leq
               | sum "<" sum             -> lt
               | sum ">" sum             -> gt
               | sum ">=" sum            -> geq
               | sum "==" sum            -> eq

    ?sum: term
        | sum "+" term                   -> plus
        | sum "-" term                   -> minus

    ?term: factor
         | term "*" factor               -> times
         | term "/" factor               -> divide
         | term "//" factor              -> floor_divide
         | term "%" factor               -> mod

    ?factor: power
           | "-" factor                  -> uminus

    ?power: atom
          | atom "**" factor             -> power

    ?atom: INT                           -> nat_lit
         | FLOAT                         -> real_lit
         | INFINITY                      -> infinity
         | "true"                        -> true
         | "false"                       -> false
         | NAME                          -> var
         | NAME "(" [arguments] ")"      -> call
         | "categorical" "(" categories ")" -> categorical
         | "infer" "(" NAME ("," arguments)? ")" -> infer
         | "sample" "(" NAME ")"         -> sample
         | NAME "[" expression "]"       -> dist_query
         | "(" expression ")"            -> parens

    arguments: argument ("," argument)*
    ?argument: expression
             | NAME "=" expression       -> named_argument

    ?categories: "{" category ("," category)* "}" -> category_dict
               | expression ("," expression)*     -> category_list
    category: expression ":" expression

    INFINITY: "∞" | "\\infty"

    %import common.CNAME -> NAME
    %import common.INT
    %import common.FLOAT
    %import common.WS

    COMMENT: /#[^\n]*/
    BLOCK_COMMENT: /\/\*(.|\n)*?\*\//
    %ignore COMMENT
    %ignore BLOCK_COMMENT
    %ignore WS
"""
"""The Lark grammar of ``.ppy``. Precedences follow Python: ``or`` < ``and`` <
``not`` < comparisons < ``+ -`` < ``* / // %`` < unary ``-`` < ``**``."""

PPY_KEYWORDS = frozenset({
    "abort", "and", "bool", "case", "categorical", "const", "def", "default",
    "dist", "else", "false", "if", "infer", "loop", "nat", "not", "observe",
    "optimize", "or", "param", "plot", "print", "query", "real", "return",
    "sample", "skip", "switch", "true", "while"
})
"""Words that cannot be used as names in ``.ppy``."""

PARSER = Lark(PPY_GRAMMAR,
              parser="lalr",
              propagate_positions=True,
              start=["start", "expression"])
"""The parser of programs (start rule ``start``) and of expressions (``expression``), with positions."""
