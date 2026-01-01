from sympy.core import Basic
from sympy.core.compatibility import iterable, as_int
from sympy.utilities.iterables import flatten

from collections import defaultdict


class Prufer(Basic):
    """
    The Prufer correspondence is an algorithm that describes the
    bijection between labeled trees and the Prufer code. A Prufer
    code of a labeled tree is unique up to isomorphism and has
    a length of n - 2.

    Prufer sequences were first used by Heinz Prufer to give a
    proof of Cayley's formula.

    Reference:
    (1) http://mathworld.wolfram.com/LabeledTree.html
    """
    _prufer_repr = None
    _tree_repr = None
    _nodes = None
    _rank = None

    @property
    def prufer_repr(self):
        """
        Returns Prufer sequence for the Prufer object.

        Examples
        ========

            >>> from sympy.combinatorics.prufer import Prufer
            >>> Prufer([[0, 3], [1, 3], [2, 3], [3, 4], [4, 5]], 6).prufer_repr
            [3, 3, 0, 0]
            >>> Prufer([1, 0, 0]).prufer_repr
            [1, 0, 0]

        See Also
        ========
        :class: 'Prufer', :function:'to_prufer()'

        """
        if self._prufer_repr is None:
            self._prufer_repr = self.to_prufer(self._tree_repr[:], self.nodes)
        return self._prufer_repr

    @property
    def tree_repr(self):
        """
        Returns the tree representation of the Prufer object.

        Examples
        ========

            >>> from sympy.combinatorics.prufer import Prufer
            >>> Prufer([[0, 3], [1, 3], [2, 3], [3, 4], [4, 5]], 6).tree_repr
            [[0, 3], [1, 3], [2, 3], [3, 4], [4, 5]]
            >>> Prufer([1, 0, 0]).tree_repr
            [[4, 1], [3, 0], [2, 0], [1, 0]]

        See Also
        ========
        :class: 'Prufer', :function:'to_tree()'

        """
        if self._tree_repr is None:
            self._tree_repr = self.to_tree(self._prufer_repr[:])
        return self._tree_repr

    @property
    def nodes(self):
        """
        Retunrs the number of nodes in the tree.

        Examples
        ======

            >>> from sympy.combinatorics.prufer import Prufer
            >>> Prufer([[0, 3], [1, 3], [2, 3], [3, 4], [4, 5]], 6).nodes
            6
            >>> Prufer([1, 0, 0]).nodes
            5

        """
        return self._nodes

    @property
    def rank(self):
        """
        Returns the rank of the Prufer sequence.

        Examples
        ========

            >>> from sympy.combinatorics.prufer import Prufer
            >>> p = Prufer([[0, 3], [1, 3], [2, 3], [3, 4], [4, 5]], 6)
            >>> p.rank
            756
            >>> p.next().rank
            757
            >>> p.prev().rank
            755

        See Also
        ========
        :class: 'Prufer', :function:'prufer_rank()'
        :class: 'Prufer', :function:'next()'
        :class: 'Prufer', :function:'prev()'

        """
        if self._rank is None:
            self._rank = self.prufer_rank()
        return self._rank

    @property
    def size(self):
        """Return the number of possible trees of this Prufer object.

        Examples
        ========

        >>> from sympy.combinatorics.prufer import Prufer
        >>> Prufer([0]*4).size == Prufer([6]*4).size == 1296
        True

        See Also
        ========

        prufer_rank, rank, next, prev

        """
        return self.prev(self.rank).prev().rank + 1

    @staticmethod
    def to_prufer(tree, n):
        """
        Convert to Prufer code.

        Examples
        ========
        >>> from sympy.combinatorics.prufer import Prufer
        >>> a = Prufer([[0, 1], [0, 2], [0, 3]], 4)
        >>> a.prufer_repr
        [0, 0]
        >>> Prufer.to_prufer([[0, 1], [0, 2], [0, 3]], 4)
        [0, 0]
        """
        n = int(n)
        d = [0]*n
        for i in tree:
            d[i[0] - 1] += 1
            d[i[1] - 1] += 1
        L = []
        for i in range(n - 2):
            for x in range(n):
                if d[x] == 1:
                    break
            for j in tree:
                if j[0] == x + 1:
                    y = j[1]
                    break
                if j[1] == x + 1:
                    y = j[0]
                    break
            L.append(y)
            d[x] -= 1
            d[y - 1] -= 1
            tree.remove(j)
        return L

    @staticmethod
    def to_tree(prufer):
        """
        Converts to tree representation.

        Examples
        ========
        >>> from sympy.combinatorics.prufer import Prufer
        >>> a = Prufer([0, 2], 4)
        >>> a.tree_repr
        [[3, 0], [1, 2], [2, 0]]
        >>> Prufer.to_tree([0, 2])
        [[3, 0], [1, 2], [2, 0]]
        """
        tree = []
        prufer.append(0)
        n = len(prufer) + 1
        d = [1]*n
        for p in prufer:
            d[p - 1] += 1
        for i in prufer:
            for j in range(n):
            # find the smallest leaf (degree = 1)
                if d[j] == 1:
                    break
            # (i, j) is the new edge that we append to the tree
            # and remove from the degree dictionary
            d[i - 1] -= 1
            d[j] -= 1
            tree.append(sorted([i, j + 1]))
        return tree

    @staticmethod
    def edges(*runs):
        """Return a list of edges and the number of nodes from the given runs
        that connect nodes in an integer-labelled tree.

        All node numbers will be shifted so that the minimum node is 0. It is
        not a problem if edges are repeated in the runs; only unique edges are
        returned. There is no assumption made about what the range of the node
        labels should be, but all nodes from the smallest through the largest
        must be present.

        Examples
        ========

        >>> from sympy.combinatorics.prufer import Prufer
        >>> Prufer.edges([1, 2, 3], [2, 4, 5]) # a T
        ([[0, 1], [1, 2], [1, 3], [3, 4]], 5)

        Duplicate edges are removed:

        >>> Prufer.edges([0, 1, 2, 3], [1, 4, 5], [1, 4, 6]) # a K
        ([[0, 1], [1, 2], [1, 4], [2, 3], [4, 5], [4, 6]], 7)

        """
        e = set()
        nmin = runs[0][0]
        for r in runs:
            for i in range(len(r) - 1):
                a, b = r[i: i + 2]
                if b < a:
                    a, b = b, a
                e.add((a, b))
        rv = []
        got = set()
        nmin = nmax = None
        for ei in e:
            for i in ei:
                got.add(i)
            nmin = min(ei[0], nmin) if nmin is not None else ei[0]
            nmax = max(ei[1], nmax) if nmax is not None else ei[1]
            rv.append(list(ei))
        missing = set(range(nmin, nmax + 1)) - got
        if missing:
            missing = [i + nmin for i in missing]
            if len(missing) == 1:
                msg = 'Node %s is missing.' % missing.pop()
            else:
                msg = 'Nodes %s are missing.' % list(sorted(missing))
            raise ValueError(msg)
        if nmin != 0:
            for i, ei in enumerate(rv):
                rv[i] = [n - nmin for n in ei]
            nmax -= nmin
        return sorted(rv), nmax + 1

    def prufer_rank(self):
        """
        Computes the rank of a Prufer sequence.
        Examples
        ========
        >>> from sympy.combinatorics.prufer import Prufer
        >>> a = Prufer([[0, 1], [0, 2], [0, 3]], 4)
        >>> a.prufer_rank()
        0

        """
        r = 0
        p = 1
        for i in range(self.nodes - 3, -1, -1):
            r += p*self.prufer_repr[i]
            p *= self.nodes
        return r

    @classmethod
    def unrank(self, rank, n):
        """
        Finds the unranked Prufer sequence.

        Examples
        ========
        >>> from sympy.combinatorics.prufer import Prufer
        >>> Prufer.unrank(0, 4)
        Prufer([0, 0])
        """
        n = int(n)
        rank = int(rank)
        L = [0]*(n - 2)
        for i in range(n - 3, -1, -1):
            L[i] = rank % n + 1
            rank = (rank - L[i] + 1)//n
        return Prufer(map(lambda x: x - 1, L))

    def __new__(cls, *args, **kw_args):
        """
        The constructor for the Prufer object.

        Examples
        ========
        >>> from sympy.combinatorics.prufer import Prufer
        >>> a = Prufer([[0, 1], [0, 2], [0, 3]], 4)
        >>> a.prufer_repr
        [0, 0]
        >>> b = Prufer([1, 3])
        >>> b.tree_repr
        [[2, 1], [1, 3], [3, 0]]
        """
        ret_obj = Basic.__new__(cls, *args, **kw_args)
        if isinstance(args[0][0], list):
            ret_obj._tree_repr = args[0]
            ret_obj._nodes = int(args[1])
        else:
            ret_obj._prufer_repr = args[0]
            ret_obj._nodes = len(ret_obj._prufer_repr) + 2
        return ret_obj

    def next(self):
        """
        Generates the next Prufer sequence.

        Examples
        ========
        >>> from sympy.combinatorics.prufer import Prufer
        >>> a = Prufer([[0, 1], [0, 2], [0, 3]], 4)
        >>> b = a.next()
        >>> b.tree_repr
        [[3, 0], [2, 1], [1, 0]]
        >>> b.rank
        1
        """
        return Prufer.unrank(self.rank + 1, self.nodes)

    def prev(self):
        """
        Generates the previous Prufer sequence.

        Examples
        ========
        >>> from sympy.combinatorics.prufer import Prufer
        >>> a = Prufer([1, 2, 1], 5)
        >>> a.rank
        25
        >>> b = a.prev()
        >>> b
        Prufer([0, 4, 4])
        >>> b.rank
        24
        """
        return Prufer.unrank(self.rank - 1, self.nodes)