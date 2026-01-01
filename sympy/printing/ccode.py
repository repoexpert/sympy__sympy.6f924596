"""
This is a shim file to provide backwards compatibility (ccode.py was renamed
to c.py in SymPy 1.7).
"""

from __future__ import print_function, division

from sympy.core import S, C
from sympy.core.compatibility import string_types
from sympy.printing.codeprinter import CodePrinter, Assignment
from sympy.printing.precedence import precedence

from sympy.core.relational import Relational

# A list of functions that are standard in C89 math.h.
# Reference: http://www.cplusplus.com/reference/clibrary/cmath/
known_functions_C89 = {
    "acos": "acos",
    "asin": "asin",
    "atan": "atan",
    "atan2": "atan2",
    "cos": "cos",
    "cosh": "cosh",
    "sin": "sin",
    "sinh": "sinh",
    "tan": "tan",
    "tanh": "tanh",
    "exp": "exp",
    "log": "log",
    "log10": "log10",
    "pow": "pow",
    "sqrt": "sqrt",
    "fabs": "fabs",
    "ceiling": "ceil",
    "floor": "floor",
}

# A list of functions that are standard in C99 math.h.
# Reference: http://www.cplusplus.com/reference/clibrary/cmath/
known_functions_C99 = {
    'Abs': 'fabs',
    'gamma': 'tgamma',
    'acos': 'acos',
    'acosh': 'acosh',
    'asin': 'asin',
    'asinh': 'asinh',
    'atan': 'atan',
    'atanh': 'atanh',
    'cbrt': 'cbrt',
    'cos': 'cos',
    'cosh': 'cosh',
    'erf': 'erf',
    'erfc': 'erfc',
    'exp': 'exp',
    'exp2': 'exp2',
    'expm1': 'expm1',
    'log': 'log',
    'log10': 'log10',
    'log1p': 'log1p',
    'log2': 'log2',
    'sin': 'sin',
    'sinh': 'sinh',
    'tan': 'tan',
    'tanh': 'tanh',
    'sqrt': 'sqrt',
    'atan2': 'atan2',
    'loggamma': 'lgamma',
    'hypot': 'hypot',
    'floor': 'floor',
    "ceiling": "ceil",
}


class CCodePrinter(CodePrinter):
    """A printer to convert python expressions to strings of c code"""
    printer_name = 'CCodePrinter'
    printmethod = "_ccode"

    _default_settings = {
        'order': None,
        'full_prec': 'auto',
        'precision': 15,
        'user_functions': {},
        'human': True,
        'contract': True,
        'dereference': set()
    }

    def __init__(self, settings={}):
        CodePrinter.__init__(self, settings)
        self.known_functions = dict(known_functions_C89)
        userfuncs = settings.get('user_functions', {})
        self.known_functions.update(userfuncs)
        self._dereference = set(settings.get('dereference', []))

    def _rate_index_position(self, p):
        return p*5

    def _get_statement(self, codestring):
        return "%s;" % codestring

    def _get_comment(self, text):
        return "// {0}".format(text)

    def _declare_number_const(self, name, value):
        return "double const {0} = {1};".format(name, value)

    def _format_code(self, lines):
        return self.indent_code(lines)

    def _traverse_matrix_indices(self, mat):
        rows, cols = mat.shape
        return ((i, j) for i in range(rows) for j in range(cols))

    def _print_Pow(self, expr):
        if "Pow" in self.known_functions:
            return self._print_Function(expr)
        PREC = precedence(expr)
        if expr.exp == -1:
            return '1.0/%s' % (self.parenthesize(expr.base, PREC))
        elif expr.exp == 0.5:
            return 'sqrt(%s)' % self._print(expr.base)
        else:
            return 'pow(%s, %s)' % (self._print(expr.base),
                                   self._print(expr.exp))

    def _print_Rational(self, expr):
        p, q = int(expr.p), int(expr.q)
        return '%d.0/%d.0' % (p, q)

    def _print_Indexed(self, expr):
        # C supports only 1-dimensional arrays
        return self._print(expr.base) + '[%s]' % self._print(expr.indices[0])

    def _print_Idx(self, expr):
        return self._print(expr.label)

    def _print_Pi(self, expr):
        return 'M_PI'

    def _print_Infinity(self, expr):
        return 'HUGE_VAL'

    def _print_NegativeInfinity(self, expr):
        return '-HUGE_VAL'

    def _print_BooleanTrue(self, expr):
        return "1"

    def _print_BooleanFalse(self, expr):
        return "0"

    def _print_bool(self, expr):
        return str(int(expr))

    def _print_Assignment(self, expr):
        from sympy.functions.elementary.piecewise import Piecewise
        from sympy.matrices.expressions.matexpr import MatrixSymbol
        if isinstance(expr.rhs, Piecewise):
            # Here we have a piecewise function, so we need to define a
            # function that implements it. This is done by printing the
            # expression passed to the Piecewise function, and making a
            # function that implements the logic of the piecewise
            # function.
            return self._print_Piecewise(expr.rhs, assign_to=expr.lhs)
        elif isinstance(expr.lhs, MatrixSymbol):
            # Here we have a Matrix assignment. The code for
            # this needs to be handled specifically to generate suitable
            # matrix operations.
            return self._print_MatrixAssignment(expr)
        else:
            lhs_code = self._print(expr.lhs)
            rhs_code = self._print(expr.rhs)
            return self._get_statement("{0} = {1}".format(lhs_code, rhs_code))

    def _print_MatrixAssignment(self, expr):
        from sympy.matrices.expressions.matexpr import MatrixSymbol
        from sympy.matrices.expressions.special import ZerosMatrix
        # It is an error to assign to a MatrixSymbol using an expression
        # that is not a Matrix Expression. This is because the dimensions
        # must match.
        if not expr.rhs.is_Matrix:
            raise TypeError("Cannot assign a scalar to a MatrixSymbol")

        if isinstance(expr.rhs, ZerosMatrix):
            return self._get_statement("memset({0}, 0, sizeof({0}))".format(
                self._print(expr.lhs)))

        # The assignment of a matrix expression to a matrix symbol is not
        # supported.
        if (expr.rhs.is_Matrix and not isinstance(expr.rhs, MatrixSymbol)):
            raise TypeError("Matrix Expressions cannot be assigned to a MatrixSymbol")

        return self._get_statement("memcpy({0}, {1}, sizeof({0}))".format(
            self._print(expr.lhs), self._print(expr.rhs)))

    def _print_MatrixElement(self, expr):
        return "{0}[{1}]".format(self._print(expr.parent),
            self._print(expr.j + expr.i*expr.parent.shape[1]))

    def _print_Symbol(self, expr):
        if expr in self._dereference:
            return '(*{0})'.format(expr.name)
        else:
            return expr.name

    def _print_sign(self, func):
        return '((({0}) > 0) - (({0}) < 0))'.format(self._print(func.args[0]))

    def indent_code(self, code):
        """Accepts a string of code or a list of code lines"""

        if isinstance(code, string_types):
            code_lines = self.indent_code(code.splitlines(True))
            return ''.join(code_lines)

        inc_token = ('{', '(', '{\n', '(\n')
        dec_token = ('}', ')')

        code = [ line.lstrip(' \t') for line in code ]

        increase = [ int(any(map(line.endswith, inc_token))) for line in code ]
        decrease = [ int(any(map(line.startswith, dec_token))) for line in code ]

        pretty = []
        level = 0
        for n, line in enumerate(code):
            if line == '' or line == '\n':
                pretty.append(line)
                continue
            level -= decrease[n]
            pretty.append("%s%s" % (self._settings["indentation"], line))
            level += increase[n]
        return pretty


def ccode(expr, assign_to=None, **settings):
    """Converts an expr to a string of c code

    Parameters
    ==========

    expr : Expr
        A sympy expression to be converted.
    assign_to : optional
        When given, the argument is used as the name of the variable to which
        the expression is assigned. Can be a string, ``Symbol``,
        ``MatrixSymbol``, or ``Indexed`` type. This is helpful in case of
        line-wrapping, or for expressions that generate multi-line statements.
    precision : integer, optional
        The precision for numbers such as pi [default=15].
    user_functions : dict, optional
        A dictionary where keys are ``Function`` class names and values are their
        C string representations. Alternatively, the dictionary value can be a
        list of tuples i.e. [(argument_test, cfunction_string)].
    dereference : iterable, optional
        An iterable of symbols that should be dereferenced in the printed code
        expression. These would be values passed by address to the function.
        For example, if ``x`` is a ``Symbol`` that corresponds to a pointer, this
        would be printed as ``(*x)``.
    human : bool, optional
        If True, the result is a single string that may contain some constant
        declarations for the number symbols. If False, the same information is
        returned in a tuple of (symbols_to_declare, not_supported_functions,
        code_text). [default=True].
    contract: bool, optional
        If True, ``Indexed`` instances are assumed to obey tensor contraction
        rules and the corresponding nested loops over indices are generated.
        Setting contract = False will not generate loops, instead the user is
        responsible to provide values for the indices in the code.
        [default=True].

    """
    return CCodePrinter(settings).doprint(expr, assign_to)


def print_ccode(expr, **settings):
    """Prints C representation of the given expression."""
    print(ccode(expr, **settings))