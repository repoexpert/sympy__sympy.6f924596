from sympy import diff, zeros, Matrix, eye, sympify, Symbol
from sympy.physics.vector import (dynamicsymbols, ReferenceFrame, Point)
from sympy.physics.mechanics.functions import _mat_inv_mul
from sympy.utilities.exceptions import SymPyDeprecationWarning
import collections
import warnings

warnings.simplefilter("always", SymPyDeprecationWarning)


__all__ = ['LagrangesMethod']


class LagrangesMethod(object):
    """Lagrange's method object.

    Explanation
    ===========

    This object generates the equations of motion in a two step procedure. The
    first step involves the initialization of LagrangesMethod by supplying the
    Lagrangian and the generalized coordinates, at the bare minimum. If there
    are any constraint equations, they can be supplied as keyword arguments.
    The Lagrange multipliers are automatically generated and are equal in
    number to the constraint equations. Similarly any non-conservative forces
    can be supplied in an iterable (as described below and also shown in the
    example) along with a ReferenceFrame. This is also discussed further in the
    __init__ method.

    Attributes
    ==========

    q, u : Matrix
        Matrices of the generalized coordinates and speeds
    forcelist : iterable
        Iterable of (Point, vector) or (ReferenceFrame, vector) tuples
        describing the forces on the system.
    bodies : iterable
        Iterable containing the rigid bodies and particles of the system.
    mass_matrix : Matrix
        The system's mass matrix
    forcing : Matrix
        The system's forcing vector
    mass_matrix_full : Matrix
        The "mass matrix" for the qdot's, qdoubledot's, and the
        lagrange multipliers (lam)
    forcing_full : Matrix
        The forcing vector for the qdot's, qdoubledot's and
        lagrange multipliers (lam)

    Examples
    ========

    This is a simple example for a one degree of freedom translational
    spring-mass-damper.

    In this example, we first need to do the kinematics.
    This involves creating generalized coordinates and their derivatives.
    Then we create a point and set its velocity in a frame.

        >>> from sympy.physics.mechanics import LagrangesMethod, Lagrangian
        >>> from sympy.physics.mechanics import ReferenceFrame, Particle, Point
        >>> from sympy.physics.mechanics import dynamicsymbols
        >>> from sympy import symbols
        >>> q = dynamicsymbols('q')
        >>> qd = dynamicsymbols('q', 1)
        >>> m, k, b = symbols('m k b')
        >>> N = ReferenceFrame('N')
        >>> P = Point('P')
        >>> P.set_vel(N, qd * N.x)

    We need to then prepare the information as required by LagrangesMethod to
    generate equations of motion.
    First we create the Particle, which has a point attached to it.
    Following this the lagrangian is created from the kinetic and potential
    energies.
    Then, an iterable of nonconservative forces/torques must be constructed,
    where each item is a (Point, Vector) or (ReferenceFrame, Vector) tuple,
    with the Vectors representing the nonconservative forces or torques.

        >>> Pa = Particle('Pa', P, m)
        >>> Pa.potential_energy = k * q**2 / 2.0
        >>> L = Lagrangian(N, Pa)
        >>> fl = [(P, -b * qd * N.x)]

    Finally we can generate the equations of motion.
    First we create the LagrangesMethod object. To do this one must supply
    the Lagrangian, and the generalized coordinates. The constraint equations,
    the forcelist, and the inertial frame may also be provided, if relevant.
    Next we generate Lagrange's equations of motion, such that:
    Lagrange's equations of motion = 0.
    We have the equations of motion at this point.

        >>> l = LagrangesMethod(L, [q], forcelist = fl, frame = N)
        >>> print(l.form_lagranges_equations())
        Matrix([[b*Derivative(q(t), t) + 1.0*k*q(t) + m*Derivative(q(t), (t, 2))]])

    We can also solve for the states using the 'rhs' method.

        >>> print(l.rhs())
        Matrix([[Derivative(q(t), t)], [(-b*Derivative(q(t), t) - 1.0*k*q(t))/m]])

    Please refer to the docstrings on each method for more details.
    """

    def __init__(self, Lagrangian, q_list, coneqs=None, forcelist=None, frame=None):
        """Supply the following for the initialization of LagrangesMethod.

        Lagrangian : Sympifyable

        q_list : list
            A list of the generalized coordinates

        coneqs : list
            A list of the holonomic and non-holonomic constraint equations.
            VERY IMPORTANT NOTE- The holonomic constraints must be
            differentiated with respect to time and then included in coneqs.

        forcelist : list
            Takes a list of (Point, Vector) or (ReferenceFrame, Vector) tuples
            which represent the force at a point or torque on a frame.
            This feature is primarily to account for the nonconservative forces
            and/or moments.

        frame : ReferenceFrame
            Supply the inertial frame. This is used to determine the
            generalized forces due to non-conservative forces.
        """

        self._L = sympify(Lagrangian)
        self.eom = None
        self._m_cd = Matrix()           # Mass Matrix of differentiated coneqs
        self._m_d = Matrix()            # Mass Matrix of dynamic equations
        self._f_cd = Matrix()           # Forcing part of the diff coneqs
        self._f_d = Matrix()            # Forcing part of the dynamic equations
        self.lam_coeffs = Matrix()      # The coeffecients of the multipliers

        if forcelist is None:
            forcelist = []
        if not isinstance(forcelist, (list, tuple)):
            raise TypeError('Force pairs must be supplied in an iterable.')
        self._forcelist = forcelist
        if frame is not None:
            if not isinstance(frame, ReferenceFrame):
                raise TypeError('frame must be a valid ReferenceFrame')
        self.inertial = frame

        self.lam_vec = Matrix()

        # In the case of holonomic constraints, the number of q's, qdots, and
        # qdoubledots are not equal to the number of degrees of freedom.
        # However, the number of u's will be equal to the number of degrees
        # of freedom.
        self._q = q_list
        self._qdots = [diff(i, dynamicsymbols._t) for i in self._q]
        self._qdoubledots = [diff(i, dynamicsymbols._t) for i in self._qdots]

        self.coneqs = coneqs

    def form_lagranges_equations(self):
        """Method to form Lagrange's equations of motion.

        Returns a vector of equations of motion using Lagrange's equations of
        the second kind.
        """

        q = self._q
        qd = self._qdots
        qdd = self._qdoubledots
        L = self._L
        n = len(q)

        #The first term in Lagrange's equations of the second kind
        self._term1 = (diff(L, qd[0])).diff(dynamicsymbols._t)
        for i in range(1, n):
            self._term1 = self._term1.row_join((diff(L, qd[i])).diff(
                dynamicsymbols._t))
        self._term1 = self._term1.T

        #The second term in Lagrange's equations of the second kind
        self._term2 = (diff(L, q[0])).T
        for i in range(1, n):
            self._term2 = self._term2.row_join((diff(L, q[i])).T)
        self._term2 = self._term2.T

        #The third term in Lagrange's equations of the second kind
        #This is the term that deals with the constraint equations
        if self.coneqs is not None:
            coneqs = self.coneqs
            m = len(coneqs)
            self.lam_vec = Matrix(dynamicsymbols('lam1:' + str(m + 1)))
            self.lam_coeffs = (Matrix(coneqs).jacobian(Matrix(qd))).T
            self._term3 = self.lam_coeffs * self.lam_vec
            diffconeqs = Matrix(coneqs).diff(dynamicsymbols._t)
            self._m_cd = diffconeqs.jacobian(Matrix(qdd))
            qddzero = dict(zip(qdd, [0] * n))
            self._f_cd = -diffconeqs.subs(qddzero)
        else:
            self._term3 = zeros(n, 1)

        #The fourth term in Lagrange's equations of the second kind
        #This is the term that deals with non-conservative forces
        if self._forcelist:
            N = self.inertial
            self._term4 = zeros(n, 1)
            for i in range(n):
                for P, F in self._forcelist:
                    if isinstance(P, ReferenceFrame):
                        self._term4[i] += F.dot(P.ang_vel_in(N).diff(qd[i], N))
                    else:
                        self._term4[i] += F.dot(P.vel(N).diff(qd[i], N))
        else:
            self._term4 = zeros(n, 1)

        self.eom = self._term1 - self._term2 - self._term3 - self._term4
        return self.eom

    @property
    def mass_matrix(self):
        """Returns the mass matrix, which is augmented by the Lagrange
        multipliers, if necessary.

        Explanation
        ===========

        If the system is described by 'n' generalized coordinates and there are
        no constraint equations then an n X n matrix is returned.

        If there are 'n' generalized coordinates and 'm' constraint equations
        have been supplied during initialization then an n X (n+m) matrix is
        returned. The (n + m - 1)th and (n + m)th columns contain the
        coefficients of the Lagrange multipliers.
        """

        if self.eom is None:
            raise ValueError('Need to compute the equations of motion first')
        if self.coneqs is not None:
            return (self._m_d).row_join(self.lam_coeffs)
        else:
            return self._m_d

    @property
    def mass_matrix_full(self):
        """Augments the coefficients of qdots to the mass_matrix."""

        if self.eom is None:
            raise ValueError('Need to compute the equations of motion first')
        n = len(self.q)
        m = len(self.coneqs)
        I = eye(n).row_join(zeros(n, n + m))
        below_eye = zeros(n + m, n)
        mass_matrix_full = self.mass_matrix.col_join(self._m_cd)
        mass_matrix_full = below_eye.row_join(mass_matrix_full)
        if self.coneqs is not None:
            mass_matrix_full = mass_matrix_full.row_join(zeros(n + m, m))
        return I.col_join(mass_matrix_full)

    @property
    def forcing(self):
        """Returns the forcing vector from 'lagranges_equations' method."""

        if self.eom is None:
            raise ValueError('Need to compute the equations of motion first')
        qdd = self._qdoubledots
        qddzero = dict(zip(qdd, [0] * len(qdd)))
        without_lam = self._term1 - self._term2 - self._term4
        return -without_lam.subs(qddzero)

    @property
    def forcing_full(self):
        """Augments qdots to the forcing vector above."""

        if self.eom is None:
            raise ValueError('Need to compute the equations of motion first')
        if self.coneqs is not None:
            return (Matrix(self._qdots)).col_join((self.forcing).col_join(self._f_cd))
        else:
            return (Matrix(self._qdots)).col_join(self.forcing)

    def rhs(self, inv_method=None):
        """Returns equations that can be solved numerically.

        Parameters
        ==========

        inv_method : str
            The specific sympy inverse matrix calculation method to use. For a
            list of valid methods, see
            :meth:`~sympy.matrices.matrices.MatrixBase.inv`
        """

        if inv_method is None:
            self._rhs = _mat_inv_mul(self.mass_matrix_full, self.forcing_full)
        else:
            self._rhs = (self.mass_matrix_full.inv(inv_method) *
                         self.forcing_full)
        return self._rhs

    @property
    def q(self):
        return self._q

    @property
    def u(self):
        return self._qdots

    @property
    def bodies(self):
        return self._bodies

    @property
    def forcelist(self):
        return self._forcelist