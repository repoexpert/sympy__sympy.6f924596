"""
This is a shim file to provide backwards compatibility (ccode.py was renamed
to c.py in SymPy 1.7).
"""
from itertools import chain

from sympy.core import S
from sympy.core.decorators import deprecated
from sympy.codegen.ast import (
    Assignment, Pointer, Variable, Declaration, Type,
    real, complex_, integer, bool_, float32, float64, float80,
    float_complex, double_complex, void
)
from sympy.codegen.cfunctions import Sqrt, exp, log, sin, cos, tan, asin, acos, atan, \
    sinh, cosh, tanh, asinh, acosh, atanh, ceiling, Abs, exp2, expm1, log10, \
    log2, log1p, Cbrt, hypot, fma, loggamma, erf, erfc
from sympy.codegen.cnodes import restrict
from sympy.codegen.matrix_nodes import MatrixSolve
from sympy.core.compatibility import string_types
from sympy.core.relational import Eq
from sympy.printing.codeprinter import CodePrinter
from sympy.printing.precedence import precedence


known_functions_C89 = {
    "Abs": "fabs",
    "Sqrt": "sqrt",
    "exp": "exp",
    "log": "log",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "ceiling": "ceil",
}

# move to C99 once CCodePrinter is removed:
_known_functions_C9X = dict(known_functions_C89, **{
    "asinh": "asinh",
    "acosh": "acosh",
    "atanh": "atanh",
    "erf": "erf",
    "gamma": "tgamma",
})
known_functions = _known_functions_C9X

known_functions_C99 = dict(_known_functions_C9X, **{
    'exp2': 'exp2',
    'expm1': 'expm1',
    'log10': 'log10',
    'log2': 'log2',
    'log1p': 'log1p',
    'Cbrt': 'cbrt',
    'hypot': 'hypot',
    'fma': 'fma',
    'loggamma': 'lgamma',
    'erfc': 'erfc',
    'Max': 'fmax',
    'Min': 'fmin'
})

# These are the core reserved words in the C language. Taken from:
# https://en.cppreference.com/w/c/keyword
reserved_words = {
    'auto', 'break', 'case', 'char', 'const', 'continue', 'default', 'do',
    'double', 'else', 'enum', 'extern', 'float', 'for', 'goto', 'if', 'int',
    'long', 'register', 'return', 'short', 'signed', 'sizeof', 'static',
    'struct', 'switch', 'typedef', 'union', 'unsigned', 'void', 'volatile',
    'while'
}

# C99 reserved words. Taken from:
# https://en.cppreference.com/w/c/keyword
reserved_words_c99 = {
    '_Bool', '_Complex', '_Imaginary', 'inline', 'restrict'
}


def get_math_macros():
    """ Returns a dictionary with keys and values of C math macros
    """
    return {'ImmutableDenseMatrix': [('M_PI', 'pi'), ('M_E', 'E'),
                                     ('M_LOG2E', 'log(E, 2)'),
                                     ('M_LOG10E', 'log(E, 10)'),
                                     ('M_LN2', 'log(2)'),
                                     ('M_LN10', 'log(10)')]}


class C89CodePrinter(CodePrinter):
    """A printer to convert python expressions to strings of C code."""
    printmethod = "_ccode"
    language = "C"
    standard = "C89"

    _default_settings = {
        'order': None,
        'full_prec': 'auto',
        'precision': 17,
        'user_functions': {},
        'human': True,
        'allow_unknown_functions': False,
        'contract': True,
        'dereference': set(),
        'error_on_reserved': False,
        'reserved_word_suffix': '_',
    }

    _ns = ''  # namespace, C++ requires this to be specified

    type_mappings = {
        real: 'double',
        float32: 'float',
        float64: 'double',
        float80: 'long double',
        complex_: 'double complex',
        float_complex: 'float complex',
        double_complex: 'double complex',
        integer: 'int',
        bool_: 'bool'
    }

    def __init__(self, settings=None):
        super(C89CodePrinter, self).__init__(settings)
        self.known_functions = dict(known_functions_C89, **(self._settings['user_functions']))
        self.reserved_words = set(reserved_words)

    def _rate_index_position(self, p):
        return p*5

    def _get_statement(self, codestring):
        return "%s;" % codestring

    def _get_comment(self, text):
        return "// {0}".format(text)

    def _declare_number_const(self, name, value):
        return "double const %s = %s;" % (name, self._print(value))

    def _format_code(self, lines):
        return self.indent_code(lines)

    def _traverse_matrix_indices(self, mat):
        rows, cols = mat.shape
        return ((i, j) for i in range(rows) for j in range(cols))

    def _get_loop_opening_ending(self, indices):
        """Returns a tuple (open_lines, close_lines) containing lists of
        strings.

        The opening lines contain the opening braces of a nested loop, and
        the closing lines contain the closing braces.

        """
        open_lines = []
        close_lines = []
        for i in indices:
            # C arrays start at 0 and end at dimension-1
            open_lines.append("for (int %s = 0; %s < %s; %s++) {" % (
                self._print(i.label), self._print(i.label),
                self._print(i.upper + 1), self._print(i.label)))
            close_lines.append("}")
        return open_lines, close_lines

    def _print_CodeBlock(self, expr):
        return '\n'.join(self._print(i) for i in expr.args)

    def _print_FunctionPrototype(self, expr):
        return '{} {}({})'.format(
            self._print(expr.return_type),
            self._print(expr.name),
            ', '.join(map(self._print, expr.parameters))
        )

    def _print_FunctionDefinition(self, expr):
        return '{proto}\n{{\n{body}\n}}'.format(
            proto=self._print(expr.prototype),
            body=self.indent_code(self._print(expr.body))
        )

    def _print_While(self, expr):
        return 'while ({condition})\n{{\n{body}\n}}'.format(
            condition=self._print(expr.condition),
            body=self.indent_code(self._print(expr.body))
        )

    def _print_Declaration(self, expr):
        var = expr.variable
        val = var.value
        if val is None:
            return self._print(var.type) + ' ' + self._print(var.name)
        return self._print(Assignment(var, val))

    def _print_Variable(self, expr):
        if expr in self._settings['dereference']:
            return '(*%s)' % expr.name
        else:
            return str(expr.name)

    def _print_Pointer(self, expr):
        return self._print(expr.type) + '*'

    def _print_restrict(self, expr):
        return 'restrict'

    def _print_Type(self, expr):
        return str(expr.name)

    def _print_FunctionCall(self, expr):
        return '{}({})'.format(
            self._print(expr.name),
            ', '.join(map(self._print, expr.parameters))
        )

    def _print_Pow(self, expr):
        if "Pow" in self.known_functions:
            return self._print_Function(expr)
        base, exp = expr.as_base_exp()
        if exp.is_integer and exp.is_number:
            if exp > 0:
                return ')*('.join([self._print(base)]*exp)
            elif exp == -1:
                return "%s1.0/(%s)" % (self._ns, self._print(base))
            else:
                return "%s1.0/(%s)" % (self._ns, self._print(expr.base**(-exp)))
        if self._settings['full_prec'] == 'auto':
            prec = 0
        else:
            prec = self._settings['full_prec']
        if exp == 0.5:
            return '%ssqrt(%s)' % (self._ns, self._print(base))
        elif exp == -0.5:
            return '%s1.0/sqrt(%s)' % (self._ns, self._print(base))
        else:
            return '%spow(%s, %s)' % (self._ns, self._print(base),
                                 self._print(exp))

    def _print_Rational(self, expr):
        if self._settings['full_prec'] == 'auto':
            prec = 0
        else:
            prec = self._settings['full_prec']
        p, q = int(expr.p), int(expr.q)
        return '%d.0L/%d.0L' % (p, q)  # Use long double for precision

    def _print_Indexed(self, expr):
        # FIXME: better support for multidimensional array
        return self._print(expr.base.label) + ''.join(
            '[' + self._print(i) + ']' for i in expr.indices)

    def _print_Idx(self, expr):
        return self._print(expr.label)

    def _print_Assignment(self, expr):
        from sympy.matrices.expressions.matexpr import MatrixSymbol
        from sympy.tensor.indexed import IndexedBase
        lhs = expr.lhs
        rhs = expr.rhs
        # We special case assignments that take multiple lines
        if isinstance(expr.rhs, MatrixSolve):
            # Here we are solving Ax = b for x.
            A = self._print(expr.rhs.matrix)
            x = self._print(expr.lhs)
            b = self._print(expr.rhs.vector)
            return ("// solving %s * %s = %s for %s\n"
                    "// Using row-based LU decomposition\n"
                    "%s_lu_solve(%s, %s, %s);" % (A, A, x, b))
        if self._settings.get('contract', True) and (isinstance(lhs, (MatrixSymbol, IndexedBase))):
            # Here we check for matrix contractibility
            if rhs.is_Matrix:
                if (lhs.shape and rhs.shape and lhs.shape == rhs.shape and
                        rhs.is_explicit):
                    return self._doprint_matrix_assignment(lhs, rhs)
        if isinstance(lhs, Variable):
            if lhs.type == Type('void') and isinstance(rhs, FunctionCall):
                # In C, functions returning void cannot be assigned to,
                # but sometimes it is convenient to "assign" them so that
                ar, fr = self.ast_helpers
                # the function call is not optimized away.
                return self._print(fr(rhs.name, rhs.parameters))
        return "%s = %s" % (self._print(lhs), self._print(rhs))

    def _doprint_matrix_assignment(self, lhs, rhs):
        # This is an optimization of matrix assignment printing
        # which loops through the data of the matrix and assigns
        # each element individually
        #
        # This is faster than the nested loop printing which is
        # done when contract=False
        lines = []
        mat_name = self._print(lhs)
        i = 0
        for (r, c) in self._traverse_matrix_indices(rhs):
            lines.append("%s[%d] = %s;" % (mat_name, i, self._print(rhs[r, c])))
            i += 1
        return "\n".join(lines)

    def _print_Infinity(self, expr):
        return 'HUGE_VAL'

    def _print_NegativeInfinity(self, expr):
        return '-HUGE_VAL'

    def _print_NaN(self, expr):
        return 'NAN'

    def _print_Piecewise(self, expr):
        # This implementation already assumes that the condition will be
        # related to one of the free symbols in the expression.
        lines = []
        if expr.has(S.true):
            for i, (e, c) in enumerate(expr.args):
                if i == 0:
                    lines.append("if (%s) {" % self._print(c))
                elif i == len(expr.args) - 1 and c == S.true:
                    lines.append("else {")
                else:
                    lines.append("else if (%s) {" % self._print(c))
                code0 = self._print(e)
                lines.append("  %s" % code0)
                lines.append("}")
            return "\n".join(lines)
        else:
            # The case where the last condition is not True
            for i, (e, c) in enumerate(expr.args):
                if i == 0:
                    lines.append("if (%s) {" % self._print(c))
                else:
                    lines.append("else if (%s) {" % self._print(c))
                code0 = self._print(e)
                lines.append("  %s" % code0)
                lines.append("}")
            return "\n".join(lines)

    def _print_MatrixElement(self, expr):
        return "{0}[{1}]".format(self.parenthesize(expr.parent,
            precedence(expr)), expr.j + expr.i*expr.parent.shape[1])

    def _print_Symbol(self, expr):
        name = super(C89CodePrinter, self)._print_Symbol(expr)
        if expr.is_integer:
            return name
        if name in self.reserved_words and self._settings['error_on_reserved']:
            msg = ('This expression includes the symbol "{}" which is a '
                   'reserved keyword in {}.').format(name, self.language)
            raise ValueError(msg)
        if name in self.reserved_words:
            return name + self._settings['reserved_word_suffix']
        return name

    def _print_Relational(self, expr):
        if self._settings['human']:
            return super(C89CodePrinter, self)._print_Relational(expr)
        return '({} != 0)'.format(self._print(expr.lhs - expr.rhs))

    def _print_Equality(self, expr):
        if self._settings['human']:
            return super(C89CodePrinter, self)._print_Equality(expr)
        return '({} == 0)'.format(self._print(expr.lhs - expr.rhs))

    def _print_Unequality(self, expr):
        if self._settings['human']:
            return super(C89CodePrinter, self)._print_Unequality(expr)
        return '({} != 0)'.format(self._print(expr.lhs - expr.rhs))

    def _print_MatrixSymbol(self, expr):
        return self._print(expr.name)

    def _print_MatrixBase(self, expr):
        return self._print(expr.name)

    def _print_Dummy(self, expr):
        # dummies should be printed as unique symbols
        return self._print(expr.name)

    def _print_zeta(self, expr):
        if len(expr.args) == 1:
            return "zeta(%s)" % self._print(expr.args[0])
        else:
            raise NotImplementedError("Multivariate zeta function is not supported")

    def _print_Max(self, expr):
        if "Max" in self.known_functions:
            return self._print_Function(expr)
        return self._print_math_func(expr, nest=True)

    def _print_Min(self, expr):
        if "Min" in self.known_functions:
            return self._print_Function(expr)
        return self._print_math_func(expr, nest=True)

    def _print_For(self, expr):
        target = self._print(expr.target)
        if isinstance(expr.iterable, Range):
            start, stop, step = expr.iterable.args
        else:
            raise NotImplementedError("Only For loops on Ranges are supported")
        body = self._print(expr.body)
        return ('for ({target} = {start}; {target} < {stop}; {target} += '
                '{step}) {{\n{body}\n}}').format(target=target, start=start,
                                               stop=stop, step=step,
                                               body=body)

    def _print_BreakToken(self, _):
        return 'break;'

    def _print_ContinueToken(self, _):
        return 'continue;'

    def _print_struct(self, expr):
        return 'struct ' + '{\n%s\n}' % self.indent_code(
            '\n'.join([self._print(arg) + ';' for arg in expr.args])
        )

    _print_union = _print_struct



class _C9XCodePrinter(object):
    # Move these methods to C99CodePrinter when removing CCodePrinter
    def _get_loop_opening_ending(self, indices):
        open_lines = []
        close_lines = []
        loopstart = "for (int %(var)s=%(start)s; %(var)s<%(end)s; %(var)s++){"  # C99
        for i in indices:
            # C arrays start at 0 and end at dimension-1
            open_lines.append(loopstart % {
                'var': self._print(i.label),
                'start': self._print(i.lower),
                'end': self._print(i.upper + 1)})
            close_lines.append("}")
        return open_lines, close_lines


@deprecated(
    last_supported_version='1.0',
    useinstead="C89CodePrinter or C99CodePrinter, e.g. ccode(..., standard='C99')",
    issue=12220,
    deprecated_since_version='1.1')
class CCodePrinter(_C9XCodePrinter, C89CodePrinter):
    """
    Deprecated.

    Alias for C89CodePrinter, for backwards compatibility.
    """
    _kf = _known_functions_C9X  # known_functions-dict to copy


class C99CodePrinter(_C9XCodePrinter, C89CodePrinter):
    standard = 'C99'
    reserved_words = set(reserved_words + reserved_words_c99)
    type_mappings=dict(chain(C89CodePrinter.type_mappings.items(), {
        bool_: '_Bool'
    }))

    def __init__(self, settings=None):
        super(C99CodePrinter, self).__init__(settings)
        self.known_functions = dict(known_functions_C99, **(self._settings['user_functions']))

    def _print_Infinity(self, expr):
        return 'INFINITY'

    def _print_NegativeInfinity(self, expr):
        return '-INFINITY'

    def _print_NaN(self, expr):
        return 'NAN'

    def _print_Pow(self, expr):
        if "Pow" in self.known_functions:
            return self._print_Function(expr)
        base, exp = expr.as_base_exp()
        if self._settings['full_prec'] == 'auto':
            prec = 0
        else:
            prec = self._settings['full_prec']
        if exp == 0.5:
            return '%ssqrt(%s)' % (self._ns, self._print(base))
        elif exp == -0.5:
            return '%s1.0/sqrt(%s)' % (self._ns, self._print(base))
        else:
            return '%spow(%s, %s)' % (self._ns, self._print(base),
                                 self._print(exp))

    def _print_Rational(self, expr):
        if self._settings['full_prec'] == 'auto':
            prec = 0
        else:
            prec = self._settings['full_prec']
        p, q = int(expr.p), int(expr.q)
        return '%d.0/%d.0' % (p, q)

    def _print_Relational(self, expr):
        return super(C89CodePrinter, self)._print_Relational(expr)

    def _print_Equality(self, expr):
        return super(C89CodePrinter, self)._print_Equality(expr)

    def _print_Unequality(self, expr):
        return super(C89CodePrinter, self)._print_Unequality(expr)

    def _print_Max(self, expr):
        return self._print_math_func(expr, nest=True)

    def _print_Min(self, expr):
        return self._print_math_func(expr, nest=True)


for k in ('Abs Sqrt exp exp2 expm1 log log10 log2 log1p Cbrt hypot fma'
          ' loggamma sin cos tan asin acos atan atan2 sinh cosh tanh asinh acosh '
          'atanh erf erfc').split():
    setattr(C99CodePrinter, '_print_%s' % k, C99CodePrinter._print_math_func)


class C11CodePrinter(C99CodePrinter):
    standard = 'C11'


c_code_printers = {
    'C89': C89CodePrinter,
    'C99': C99CodePrinter,
    'C11': C11CodePrinter
}


def ccode(expr, assign_to=None, standard='C99', **settings):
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
    standard : str, optional
        String specifying the standard of C code to generate. Supported
        standards are 'C89', 'C99', 'C11'. The default is 'C99'.
    precision : integer, optional
        The precision for numbers such as pi [default=17].
    user_functions : dict, optional
        A dictionary where keys are ``Function`` instances and values are their
        string representations. Alternatively, the dictionary value can be a
        list of tuples i.e. [(argument_test, cfunction_string)].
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
    dereference : iterable, optional
        An iterable of symbols that should be dereferenced when printing (i.e.
        be printed with a ``*``).
    error_on_reserved : bool, optional
        If True, printing an expression containing a C reserved word as a symbol
        will raise a ``ValueError``. If False, the symbol will be printed with a
        trailing underscore. [default=False].
    reserved_word_suffix : str, optional
        The suffix to append to symbols that are reserved words. The default is
        a single underscore.

    Examples
    ========

    >>> from sympy import ccode, symbols, Rational, sin, ceiling, Abs, Function
    >>> x, y = symbols("x,y")
    >>> ccode(sin(x)**2 + cos(y)**2)
    'pow(sin(x), 2) + pow(cos(y), 2)'

    Simple custom printing can be defined for certain types by passing a
    dictionary of {"type" : "function"} to the ``user_functions`` kwarg.
    Alternatively, the dictionary value can be a list of tuples i.e.
    [(argument_test, cfunction_string)].

    >>> custom_functions = {
    ...   "ceiling": "CEIL",
    ...   "Abs": [(lambda x: not x.is_integer, "fabs"),
    ...           (lambda x: x.is_integer, "abs")]
    ... }
    >>> ccode(Abs(x) + ceiling(y), user_functions=custom_functions)
    'fabs(x) + CEIL(y)'

    ``Piecewise`` expressions are converted into conditionals. If an
    ``assign_to`` variable is provided an if statement is created, otherwise
    the ternary operator is used. Note that if the ``Piecewise`` lacks a
    default term, represented by ``(expr, True)`` then an error will be thrown.
    This is to prevent generating an expression that may not evaluate to
    anything.

    >>> from sympy import Piecewise
    >>> expr = Piecewise((x, x < 1), (x**2, True))
    >>> ccode(expr, y)
    'if (x < 1) {\\n  y = x;\\n}\\nelse {\\n  y = pow(x, 2);\\n}'

    Support for matrices is also present. With ``contract=True``, declarations of
    contracted variables will be avoided.

    >>> from sympy import Matrix, MatrixSymbol
    >>> A = MatrixSymbol('A', 3, 1)
    >>> B = Matrix([[1],[2],[3]])
    >>> ccode(A, standard='C89')
    'A'
    >>> ccode(B, A, standard='C89')
    'A[0] = 1;\\nA[1] = 2;\\nA[2] = 3;'

    ``ccode`` also supports printing code to solve linear systems of equations.
    This is done by passing a ``MatrixSolve`` object to ``ccode``.

    >>> from sympy.codegen.matrix_nodes import MatrixSolve
    >>> A = Matrix([[1, 1], [1, 2]])
    >>> x = MatrixSymbol('x', 2, 1)
    >>> b = Matrix([[2], [3]])
    >>> ccode(MatrixSolve(A, x, b))
    '// solving A * x = b for x...

    By default, ``ccode`` uses the ``C99`` standard. To generate code for a
    different standard, use the ``standard`` keyword argument.

    >>> ccode(Abs(x), standard='C89')
    'fabs(x)'

    """
    if isinstance(expr, string_types):
        if assign_to:
            raise TypeError("expr must be a sympy expression, not a string")
        return expr
    if standard.upper() not in c_code_printers:
        raise ValueError("Unknown standard: %s" % standard)
    printer = c_code_printers[standard.upper()](settings)
    return printer.doprint(expr, assign_to)


def print_ccode(expr, **settings):
    """Prints C representation of the given expression."""
    print(ccode(expr, **settings))