"""
Fortran code printer

The FCodePrinter converts single SymPy expressions into single Fortran
expressions, using the functions defined in the Fortran 77 standard where
possible.

A complete code generator, which uses this printer, can be found in
sympy.utilities.codegen. The codegen module can be used to generate complete
subroutines and derived type definitions.

The Fortran language standard has undergone several revisions, and different
compilers support different subsets of the standards. The default standard is
Fortran 77. Use the ``standard`` option to specify a different standard.
The list of supported standards is: 66, 77, 90, 95, 2003, 2008.
See http://www.star.le.ac.uk/~cgp/prof77.html for a good introduction to
Fortran 77.

Fortran is a case-insensitive language. This might cause trouble because
SymPy is case sensitive. The implementation below does not care and leaves
the responsibility for generating properly cased Fortran code to the user.
"""

from __future__ import print_function, division

from collections import defaultdict
from itertools import chain
import string

from sympy.core import S, Add, N, Float
from sympy.core.compatibility import string_types, range
from sympy.core.function import Function
from sympy.core.relational import Eq
from sympy.sets import Range
from sympy.printing.codeprinter import CodePrinter
from sympy.printing.precedence import precedence

# A list of all supported standards
all_fortran_standards = {66, 77, 90, 95, 2003, 2008}

# Dictionaries mapping SymPy function names to Fortran function names
# and a list of possible standards.
#
# Three cases are supported:
#
# 1. The name of the function is the same in SymPy and in Fortran.
#    The standards supported are specified as a set of numbers.
#
#    'Function': {77, 90, 95, 2003, 2008}
#
# 2. The name of the function is different in SymPy and in Fortran.
#    The standards supported are specified as a set of numbers.
#
#    'SympyName': ('fortran_name', {77, 90, 95, 2003, 2008})
#
# 3. The name of the function is different in SymPy and in Fortran and
#    the name in Fortran depends on the type of the argument.
#    The standards supported are specified as a set of numbers.
#
#    'SympyName': (
#        {
#            'real': 'fortran_name_real',
#            'complex': 'fortran_name_complex'
#        },
#        {77, 90, 95, 2003, 2008}
#    )
#
known_functions = {
    # Simple functions
    'Abs': ({'real': 'abs', 'complex': 'cabs'}, all_fortran_standards),
    'acos': {77, 90, 95, 2003, 2008},
    'asin': {77, 90, 95, 2003, 2008},
    'atan': {77, 90, 95, 2003, 2008},
    'atan2': {77, 90, 95, 2003, 2008},
    'ceiling': ('nint', {77, 90, 95, 2003, 2008}),
    'conjugate': ('conjg', {77, 90, 95, 2003, 2008}),
    'cos': ({'real': 'cos', 'complex': 'ccos'}, all_fortran_standards),
    'cosh': {77, 90, 95, 2003, 2008},
    'exp': ({'real': 'exp', 'complex': 'cexp'}, all_fortran_standards),
    'floor': ('aint', {77, 90, 95, 2003, 2008}),
    'log': ({'real': 'log', 'complex': 'clog'}, all_fortran_standards),
    'sign': ('sign', {77, 90, 95, 2003, 2008}),
    'sin': ({'real': 'sin', 'complex': 'csin'}, all_fortran_standards),
    'sinh': {77, 90, 95, 2003, 2008},
    'sqrt': ({'real': 'sqrt', 'complex': 'csqrt'}, all_fortran_standards),
    'tan': {77, 90, 95, 2003, 2008},
    'tanh': {77, 90, 95, 2003, 2008},
    # Fortran intrinsic functions
    'Max': ('max', all_fortran_standards),
    'Min': ('min', all_fortran_standards),
}


class FCodePrinter(CodePrinter):
    """A printer to convert SymPy expressions to Fortran code."""
    printmethod = "_fcode"
    language = "Fortran"

    _default_settings = {
        'order': None,
        'full_prec': 'auto',
        'precision': 15,
        'user_functions': {},
        'human': True,
        'source_format': 'fixed',
        'contract': True,
        'standard': 77,
    }

    _operators = {
        'and': '.and.',
        'or': '.or.',
        'xor': '.neqv.',
        'equivalent': '.eqv.',
        'not': '.not. ',
    }

    def __init__(self, settings={}):
        self.type_aliases = dict(chain(self.type_aliases.items(),
                                       settings.pop('type_aliases', {}).items()))
        self.type_mappings = dict(chain(self.type_mappings.items(),
                                        settings.pop('type_mappings', {}).items()))
        CodePrinter.__init__(self, settings)
        self.known_functions = dict(known_functions)
        userfuncs = settings.get('user_functions', {})
        self.known_functions.update(userfuncs)
        self._precision = self._settings['precision']
        self.standard = self._settings['standard']
        if self.standard not in all_fortran_standards:
            raise ValueError("Unknown Fortran standard: %s" % self.standard)
        # For standards earlier than Fortran 95, we need to add a character
        # to the line continuation string.
        if self.standard < 90:
            self._settings['line_continuation_character'] = '&'
        # Use the appropriate exponent indicator
        if self.standard >= 95:
            self.type_mappings[Float] = 'real(kind=%s)' % self._precision
        else:
            self.type_mappings[Float] = 'double precision'
        self.prec_string = self._print_kind_func(self._precision)
        self.error_on_reserved = settings.get('error_on_reserved', False)
        self.reserved_words = set(settings.get('reserved_words', []))
        self.module_imports = defaultdict(set)
        self.parenthesize_super = settings.get('parenthesize_super', True)
        self._not_supported = set()
        self._number_symbols = set()
        self._hprint_statements = []
        self._hprint_labels = {}
        self._code_lines = []
        self._indent = 0
        self._additional_declarations = []
        self._using_modules = set()
        self._current_module = None
        self._visibilities = {}
        self._p, self._p_val = self._create_precision_tuple()
        self._settings['inline'] = self._settings.get('inline', True)
        self._settings['dereference'] = set(self._settings.get('dereference', []))
        self._settings['func_ptr_dereference'] = set(self._settings.get('func_ptr_dereference', []))
        self._settings['array_format'] = self._settings.get('array_format', 'auto')
        self._settings['allocatable'] = set(self._settings.get('allocatable', []))
        self._settings['optional'] = set(self._settings.get('optional', []))
        self._settings['intent'] = dict(self._settings.get('intent', {}))
        self._settings['parameter'] = set(self._settings.get('parameter', []))
        self._settings['value'] = set(self._settings.get('value', []))
        self._settings['standard'] = self._settings.get('standard', 77)
        self._settings['type_aliases'] = self.type_aliases
        self._settings['type_mappings'] = self.type_mappings
        self._settings['module_uses'] = self.module_uses
        self._settings['intrinsic_modules'] = self._settings.get('intrinsic_modules',
            {'iso_c_binding', 'iso_fortran_env'})
        self._settings['always_implicit'] = self._settings.get('always_implicit', False)
        self._settings['implicit_rules'] = self._settings.get('implicit_rules',
            [('A', 'H'), ('O', 'Z')])
        self._settings['bind_C_name'] = self._settings.get('bind_C_name', None)
        self._settings['source_format'] = self._settings.get('source_format', 'fixed')
        self._settings['contract'] = self._settings.get('contract', True)
        self._validate_settings(('order', 'full_prec', 'precision',
                              'user_functions', 'human', 'source_format',
                              'contract', 'standard'))
        self.module_uses = defaultdict(set)  # e.g.: use iso_c_binding, only: c_int


    @property
    def _lead(self):
        if self._settings['source_format'] == 'fixed':
            return "      "
        elif self._settings['source_format'] == 'free':
            return ""
        else:
            raise ValueError("Unknown source format: %s" % self._settings['source_format'])

    def _rate_index_position(self, p):
        return -p*5

    def _get_statement(self, codestring):
        if self._settings['source_format'] == 'fixed':
            return codestring
        else:
            return self._lead + codestring

    def _get_comment(self, text):
        return "! {0}".format(text)

    def _declare_number_const(self, name, value):
        return "parameter (%s = %s)" % (name, value)

    def _format_code(self, lines):
        return self.indent_code(lines)

    def _print_NumberSymbol(self, expr):
        # A NumberSymbol is not implemented in this CodePrinter.
        # We need to express it as a parameter or some other constant.
        # For now, the only context that uses this is related to array
        # ranges, so we just print the name of the symbol.
        return self._print(expr.name)

    def _print_Dummy(self, expr):
        return self._print(expr.name)

    def _print_Str(self, expr):
        return "'%s'" % expr

    def _print_kind_func(self, prec):
        if self.standard >= 95:
            return "kind(%s)" % prec
        else:
            return ""

    def _print_float_kind_func(self, prec):
        if self.standard >= 95:
            return "kind=%s" % prec
        else:
            return ""

    def _print_Add(self, expr):
        # purpose: print complex numbers nicely in Fortran.
        # collect the purely real and purely imaginary parts:
        pure_real = []
        pure_imaginary = []
        other = []
        for arg in expr.args:
            if arg.is_real:
                pure_real.append(arg)
            elif arg.is_imaginary:
                pure_imaginary.append(arg)
            else:
                other.append(arg)
        if len(pure_imaginary) > 0:
            if len(pure_real) > 0:
                real_part = self._print(Add(*pure_real))
            else:
                real_part = "0.0"
            if self.standard >= 95:
                real_part += "_" + self.prec_string
            imag_part = self._print(Add(*[S.ImaginaryUnit*x for x in pure_imaginary]))
            if self.standard >= 95:
                imag_part += "_" + self.prec_string
            if len(other) > 0:
                return "(%s, %s) + %s" % (real_part, imag_part, self._print(Add(*other)))
            else:
                return "(%s, %s)" % (real_part, imag_part)
        else:
            return CodePrinter._print_Add(self, expr)

    def _print_Function(self, expr):
        # All constant function args are evaluated as floats
        prec = self._precision
        args = [N(a, prec) for a in expr.args]
        eval_expr = expr.func(*args)
        if not isinstance(eval_expr, Function):
            return self._print(eval_expr)
        else:
            return CodePrinter._print_Function(self, expr)

    def _print_ImaginaryUnit(self, expr):
        # purpose: print complex numbers nicely in Fortran.
        if self.standard >= 95:
            return "(0.0_%s, 1.0_%s)" % (self.prec_string, self.prec_string)
        else:
            return "(0.0, 1.0)"

    def _print_int(self, expr):
        return str(expr)

    def _print_Integer(self, expr):
        return str(expr.p)

    def _print_Rational(self, expr):
        if self._settings['full_prec'] == 'auto':
            p, q = int(expr.p), int(expr.q)
            return "%d.0/%d.0" % (p, q)
        elif self._settings['full_prec']:
            return "%d.0d0/%d.0d0" % (expr.p, expr.q)
        else:
            return self._print(expr.evalf(self._precision))

    def _print_Float(self, expr):
        printed = CodePrinter._print_Float(self, expr)
        if self.standard < 95:
            if 'd' not in printed and 'D' not in printed:
                printed = printed.replace('e', 'd')
        else:
            printed = printed.replace('e', 'E')
            if 'E' in printed:
                printed += "_" + self.prec_string
        return printed

    def _print_Pow(self, expr):
        PREC = precedence(expr)
        if expr.exp == -1:
            return "1.0/%s" % (self.parenthesize(expr.base, PREC))
        elif expr.exp == 0.5:
            return "sqrt(%s)" % self._print(expr.base)
        else:
            return CodePrinter._print_Pow(self, expr)

    def _print_Relational(self, expr):
        PREC = precedence(expr)
        if isinstance(expr, Eq):
            L = self.parenthesize(expr.lhs, PREC)
            R = self.parenthesize(expr.rhs, PREC)
            return "%s .eq. %s" % (L, R)
        return CodePrinter._print_Relational(self, expr)

    def _print_MatrixElement(self, expr):
        return "%s(%s)" % (expr.parent, self._print(expr.indices))

    def _print_Indexed(self, expr):
        # Fortran arrays are one-based by default
        if self._settings['source_format'] == 'free' and self.standard >= 90:
            # Fortran 90 and newer allows array constructors
            return "[%s]" % self.stringify(expr.indices, ", ")
        else:
            # Older standards require a different syntax
            return "%s(%s)" % (self._print(expr.base.label),
                self.stringify([i + 1 for i in expr.indices], ", "))

    def _print_Idx(self, expr):
        # Fortran arrays are one-based by default
        return self._print(expr.label + 1)

    def _print_Sum(self, expr):
        if len(expr.limits) > 1:
            raise ValueError("Fortran only supports a single summation limit")
        if isinstance(expr.limits[0][1], Range):
            raise ValueError("Fortran only supports summation limits that are variables")
        return "sum(%s)" % self._print(expr.function)

    def _print_Piecewise(self, expr):
        if expr.args[-1].cond != True:
            # We need the last conditional to be a True, otherwise the resulting
            # function may not return a result.
            raise ValueError("All Piecewise expressions must contain an "
                             "(expr, True) statement to be used in FCodePrinter")
        lines = []
        if self._settings['human']:
            for i, (e, c) in enumerate(expr.args):
                if i == 0:
                    lines.append("if (%s) then" % self._print(c))
                elif i == len(expr.args) - 1 and c == True:
                    lines.append("else")
                else:
                    lines.append("else if (%s) then" % self._print(c))
                lines.append("  %s" % self._print(e))
            lines.append("end if")
            return "\n".join(lines)
        else:
            # Use a select-case statement
            # The print method for Piecewise will not be called recursively if
            # the parent expression is not a Piecewise. This is not ideal, but
            # results in clean code.
            # Find a suitable id for the case variable
            if self._settings['assign_to'] is None:
                raise ValueError("To generate code for a Piecewise expression, "
                                 "the assign_to argument is required.")
            case_id = self._print(self._settings['assign_to'])
            lines.append("select case (%s)" % case_id)
            for i, (e, c) in enumerate(expr.args):
                if i == len(expr.args) - 1 and c == True:
                    lines.append("case default")
                else:
                    lines.append("case (%s)" % self._print(c))
                lines.append("  %s = %s" % (case_id, self._print(e)))
            lines.append("end select")
            return "\n".join(lines)

    def _print_sinc(self, expr):
        if not expr.args:
            return '1'
        x = expr.args[0]
        if self.standard >= 2008:
            # Note: the BESSEL_JN function is part of a module.
            # The user is responsible for adding the correct USE statement.
            self.module_uses['bessel_jn'].add('bessel_jn')
            return "bessel_jn(0, %s)" % self._print(x)
        else:
            # Fall back to a Piecewise expression
            return self._print(expr.rewrite(Piecewise))

    def _print_besseli(self, expr):
        if self.standard >= 2008:
            # Note: the bessel_i0, bessel_i1, and bessel_in functions are
            # part of a module. The user is responsible for adding the
            # correct USE statement.
            n, x = expr.args
            if n == 0:
                self.module_uses['bessel_in'].add('bessel_i0')
                return "bessel_i0(%s)" % self._print(x)
            elif n == 1:
                self.module_uses['bessel_in'].add('bessel_i1')
                return "bessel_i1(%s)" % self._print(x)
            else:
                self.module_uses['bessel_in'].add('bessel_in')
                return "bessel_in(%s, %s)" % (self._print(n), self._print(x))
        else:
            # Fall back to a direct implementation
            return CodePrinter._print_Function(self, expr)

    def _print_besselj(self, expr):
        if self.standard >= 2008:
            # Note: the bessel_j0, bessel_j1, and bessel_jn functions are
            # part of a module. The user is responsible for adding the
            # correct USE statement.
            n, x = expr.args
            if n == 0:
                self.module_uses['bessel_jn'].add('bessel_j0')
                return "bessel_j0(%s)" % self._print(x)
            elif n == 1:
                self.module_uses['bessel_jn'].add('bessel_j1')
                return "bessel_j1(%s)" % self._print(x)
            else:
                self.module_uses['bessel_jn'].add('bessel_jn')
                return "bessel_jn(%s, %s)" % (self._print(n), self._print(x))
        else:
            # Fall back to a direct implementation
            return CodePrinter._print_Function(self, expr)

    def _print_bessely(self, expr):
        if self.standard >= 2008:
            # Note: the bessel_y0, bessel_y1, and bessel_yn functions are
            # part of a module. The user is responsible for adding the
            # correct USE statement.
            n, x = expr.args
            if n == 0:
                self.module_uses['bessel_yn'].add('bessel_y0')
                return "bessel_y0(%s)" % self._print(x)
            elif n == 1:
                self.module_uses['bessel_yn'].add('bessel_y1')
                return "bessel_y1(%s)" % self._print(x)
            else:
                self.module_uses['bessel_yn'].add('bessel_yn')
                return "bessel_yn(%s, %s)" % (self._print(n), self._print(x))
        else:
            # Fall back to a direct implementation
            return CodePrinter._print_Function(self, expr)

    def _print_erf(self, expr):
        if self.standard >= 2008:
            # Note: the erf function is part of a module.
            # The user is responsible for adding the correct USE statement.
            self.module_uses['erf'].add('erf')
            return "erf(%s)" % self._print(expr.args[0])
        else:
            # Fall back to a direct implementation
            return CodePrinter._print_Function(self, expr)

    def _print_erfc(self, expr):
        if self.standard >= 2008:
            # Note: the erfc function is part of a module.
            # The user is responsible for adding the correct USE statement.
            self.module_uses['erfc'].add('erfc')
            return "erfc(%s)" % self._print(expr.args[0])
        else:
            # Fall back to a direct implementation
            return CodePrinter._print_Function(self, expr)

    def _print_gamma(self, expr):
        if self.standard >= 2008:
            # Note: the gamma function is part of a module.
            # The user is responsible for adding the correct USE statement.
            self.module_uses['gamma'].add('gamma')
            return "gamma(%s)" % self._print(expr.args[0])
        else:
            # Fall back to a direct implementation
            return CodePrinter._print_Function(self, expr)

    def _print_loggamma(self, expr):
        if self.standard >= 2008:
            # Note: the log_gamma function is part of a module.
            # The user is responsible for adding the correct USE statement.
            self.module_uses['log_gamma'].add('log_gamma')
            return "log_gamma(%s)" % self._print(expr.args[0])
        else:
            # Fall back to a direct implementation
            return CodePrinter._print_Function(self, expr)

    def _print_Normal(self, expr):
        if self.standard >= 2008:
            # Note: the norm2 function is part of a module.
            # The user is responsible for adding the correct USE statement.
            self.module_uses['norm2'].add('norm2')
            return "norm2(%s)" % self._print(expr.args[0])
        else:
            # Fall back to a direct implementation
            return CodePrinter._print_Function(self, expr)

    def _print_hypot(self, expr):
        if self.standard >= 2008:
            # Note: the hypot function is part of a module.
            # The user is responsible for adding the correct USE statement.
            self.module_uses['hypot'].add('hypot')
            return "hypot(%s, %s)" % (self._print(expr.args[0]), self._print(expr.args[1]))
        else:
            # Fall back to a direct implementation
            return CodePrinter._print_Function(self, expr)

    def indent_code(self, codelines):
        """Accepts a string of code or a list of code lines"""
        if isinstance(codelines, string_types):
            codelines = codelines.splitlines(True)
        # Fortran fixed format has a maximum line length of 72 characters.
        # Free format has a maximum line length of 132 characters.
        if self._settings['source_format'] == 'fixed':
            max_len = 72
        else:
            max_len = 132
        # The first line of code has to be indented differently in fixed format.
        if self._settings['source_format'] == 'fixed':
            line_starter = self._lead
        else:
            line_starter = ""
        # Do the indentation
        inc_keyword = ('do ', 'if(', 'if ', 'do\n', 'if(\n')
        dec_keyword = ('end do', 'end if', 'enddo', 'endif')
        code = []
        for line in codelines:
            if line.startswith(dec_keyword):
                self.dedent()
            # The first line of a continuation has to be treated differently
            # in fixed format.
            if self._settings['source_format'] == 'fixed':
                continuation_starter = "     @ "
            else:
                continuation_starter = "& "
            # Indent and split long lines
            code.extend(self.indent_tool.indent_and_break(
                line, max_len, line_starter, continuation_starter))
            if line.startswith(inc_keyword):
                self.indent()
        return "\n".join(code)


def fcode(expr, assign_to=None, **settings):
    """Converts an expr to a string of Fortran 77 code.

    Parameters
    ==========

    expr : Expr
        A SymPy expression to be converted.
    assign_to : string, optional
        When given, the argument is used as the name of the variable to which
        the Fortran expression is assigned. (This is helpful in case of
        long expressions.)
    precision : integer, optional
        The precision for numbers such as pi [default=15].
    user_functions : dict, optional
        A dictionary where keys are ``Function`` instances and values are their
        string representations. Alternatively, the dictionary value can be a
        list of tuples i.e. [(argument_test, cfunction_string)]. See below
        for examples.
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
    source_format : optional
        The source format can be 'fixed' or 'free'. If not given, the
        environment variable 'SYMPY_FORTRAN_SOURCE_FORMAT' is looked for.
        If it is not found, 'fixed' is used. [default='fixed']
    standard : integer, optional
        The Fortran standard to be used. This is important for the kind-parameter
        of real variables. Supported standards are 66, 77, 90, 95, 2003, and
        2008. The default is 77.
        Note that currently the only distinction internally is between
        standards before 95, and those 95 and after. This may change later as
        more features are added.

    Examples
    ========

    >>> from sympy import fcode, symbols, sin, pi
    >>> x = symbols('x')
    >>> fcode(sin(x), assign_to="y")
    '      y = sin(x)'
    >>> fcode(pi)
    '      parameter (pi = 3.14159265358979)'
    >>> fcode(pi, precision=25)
    '      parameter (pi = 3.141592653589793238462643)'
    >>> fcode(sin(x), source_format='free')
    'sin(x)'

    """
    return FCodePrinter(settings).doprint(expr, assign_to)


def print_fcode(expr, **settings):
    """Prints the Fortran representation of the given expression.

       See fcode for the meaning of the optional arguments.
    """
    print(fcode(expr, **settings))