__author__ = 'Abel Carreras'
__version__ = '1.3.3'

from posym.tools import list_round, get_principal_axis_angles
from posym.pointgroup import PointGroup
from posym.basis import BasisFunction, _pack_primitives
from posym.integrals import _function_overlap, _primitive_overlap_matrix
from posym.config import Configuration
from posym.tools import uniform_euler_scan, collapse_limit, fibonacci_scan
from posym.permutation import generate_permutation_set, PermutationSet, get_restricted_symbols
from posym.permutation.hungarian import get_permutation_hungarian
from posym.errors import InvalidRepresentation, IncoherenceWarning
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize
import numpy as np
import pandas as pd
import warnings


cache_orientation = {}
def get_hash(coordinates, symbols, group):
    return hash((np.array2string(coordinates, precision=2), tuple(symbols), group))


ANGS_TO_AU = 1.8897259886


def _orbital_overlap_matrices(orbitals, transformations):
    """
    Overlaps between orbitals under a list of 3x3 transformations. The orbitals of a
    calculation share their primitives (they differ only in the coefficients), so the
    overlaps are computed from one matrix of primitive overlaps per transformation,
    S[a, b] = <g_a | M g_b>, as C S C^T. Private API.

    :param orbitals: list of BasisFunction
    :param transformations: list of 3x3 matrices
    :return: list of arrays O, one per transformation, with O[i, j] = <orbitals[j] | M orbitals[i]>
    """
    index = {}
    primitives = []
    rows, columns, values = [], [], []
    for i, orbital in enumerate(orbitals):
        for primitive, coefficient in zip(orbital.primitive_gaussians, orbital.coefficients):
            poly_coeff = np.asarray(primitive.poly_coeff)
            key = (float(primitive.alpha), float(primitive.prefactor), np.asarray(primitive.center, dtype=float).tobytes(),
                   poly_coeff.shape, poly_coeff.dtype.str, poly_coeff.tobytes())
            if key not in index:
                index[key] = len(primitives)
                primitives.append(primitive)
            rows.append(i)
            columns.append(index[key])
            values.append(coefficient)

    # coefficients may also be stored as one-element arrays (e.g. orbitals built with older
    # versions of get_basis_set_pyscf)
    coefficients = np.zeros((len(orbitals), len(primitives)))
    np.add.at(coefficients, (rows, columns), np.asarray(values, dtype=float).reshape(len(values)))
    packed = _pack_primitives(primitives)

    overlaps = []
    for matrix in transformations:
        primitive_overlaps = _primitive_overlap_matrix(packed, packed, matrix)
        overlaps.append((coefficients @ primitive_overlaps @ coefficients.T).T)

    return overlaps


def _get_normalized_overlaps(orbitals, point_group, orientation):
    """
    Normalized overlap matrices between orbitals for every symmetry operation of a group:
    matrix[i, j] = <orbital_j | R orbital_i> / (<i|i> <j|j>). Private API.

    :param orbitals: list of BasisFunction
    :param point_group: PointGroup
    :param orientation: scipy Rotation with the orientation of the symmetry elements
    :return: list with, for each operation class, the list of matrices of its sub-operations
    """
    transformations = [[op._get_transformation_matrix(orientation)
                        for op in point_group.get_sub_operations(operation.label)]
                       for operation in point_group.operations]

    flat = [np.identity(3)] + [matrix for group in transformations for matrix in group]
    overlaps = _orbital_overlap_matrices(orbitals, flat)

    self_similarity = np.diag(overlaps[0])
    normalization = np.outer(self_similarity, self_similarity)

    grouped = []
    n = 1
    for group in transformations:
        grouped.append([matrix / normalization for matrix in overlaps[n:n + len(group)]])
        n += len(group)

    return grouped


class SymmetryObject:
    """
    Main symmetry object that abstracts an element in the g-module space.

    Supports direct sum (``+``) and direct product (``*``) operations,
    and can be decomposed into irreducible representations of any
    supported point group.
    """
    def __init__(self, group: str, rep: pd.Series, normalize: bool=False):
        """

        :param group: point group label (case-insensitive, e.g. ``'Td'``)
        :param rep: symmetry representation as a ``pd.Series`` indexed by
                    operation labels, or a string IR label (deprecated;
                    use :meth:`from_label` instead)
        :param normalize: if True, normalize the representation so the
                          totally symmetric component equals 1
        """

        self._pg = PointGroup(group)
        self._group = group.lower()

        if isinstance(rep, str):
            warnings.warn('initialize with SymmetryObject.from_label(irrep) instead', DeprecationWarning)
            if rep not in self._pg.ir_labels:
                raise InvalidRepresentation(rep, self._pg)

            self._op_representation = self._pg.ir_table[rep]

        elif isinstance(rep, pd.Series):
            if np.all(self._pg.ir_table.sort_index().index == rep.sort_index().index):
                self._op_representation = rep.reindex(self._pg.ir_table.index)
            else:
                raise InvalidRepresentation(rep, self._pg)

        if normalize:
            op_rep = np.dot(self._pg.trans_matrix_norm, np.dot(self._pg.trans_matrix_inv, self._op_representation.values))
            self._op_representation = pd.Series(op_rep, index=self._pg.op_labels)

    @classmethod
    def from_label(cls, group: str, rep: str):
        """
        Create a SymmetryObject from an irreducible representation label.

        :param group: point group label (case-insensitive)
        :param rep: IR label string, e.g. ``'A1'``, ``'T2'``, ``'E'``
        :return: a new SymmetryObject for the given IR
        :raises InvalidRepresentation: if the label is not valid for the group
        """

        pg = PointGroup(group)

        if rep not in pg.ir_labels:
            raise InvalidRepresentation(rep, pg)

        op_rep = pg.ir_table[rep]

        return cls(group, op_rep, normalize=False)

    def get_reduced_op_representation(self):
        """
        Return the reduced operator representation vector.

        For each operation class, averages the overlap values across
        degenerate sub-operations to produce a single scalar per class.

        :return: ``pd.Series`` indexed by operation class labels
        """
        red_values = []
        for value in self._op_representation.values:
            red_values.append(np.average(value))
        return pd.Series(red_values, index=self._op_representation.index)

    def get_op_representation(self):
        """
        Return the raw operator representation vector.

        :return: ``pd.Series`` of operation overlaps indexed by class labels
        """
        return self._op_representation

    def get_ir_representation(self):
        """
        Return the irreducible representation vector.

        Converts the operator representation to IR coefficients using
        the inverse transformation matrix of the point group.

        :return: ``pd.Series`` of IR coefficients indexed by IR labels
        """
        ir_rep = np.dot(self._pg.trans_matrix_inv, self.get_reduced_op_representation().values)
        return pd.Series(ir_rep, index=self._pg.ir_labels)

    def get_point_group(self):
        """
        Return the associated point group.

        :return: :class:`PointGroup` object
        """
        return self._pg

    @property
    def measure(self):
        """
        Continuous Symmetry Measure (CSM) from IR decomposition.

        :math:`S(G) = 100 \\times \\left(1 - \\frac{c_{\\text{A1}}}{c_{\\text{total}}}\\right)`

        where :math:`c_{\\text{A1}}` is the coefficient of the totally
        symmetric IR and :math:`c_{\\text{total}}` is the sum of all
        IR coefficients.

        :return: CSM value as a float (0 = perfect symmetry)
        """
        norm = self.get_reduced_op_representation().values[0]
        return 100*(1-np.array(self.get_ir_representation().values[0])/norm)

    def __str__(self):

        ir_rep = self.get_ir_representation().values
        ir_rep = list_round(ir_rep)

        ir_labels = self.get_ir_representation().index

        str = ''
        for i, r in enumerate(ir_rep):
            if np.add.reduce(np.square(ir_rep[:i])) > 0 and r > 0:
                    str += ' + '
            elif r < 0:
                    str += ' - '
            if np.abs(r - 1) < 2e-2:
                str += ir_labels[i]
            elif np.abs(r) > 0:
                str += '{} {}'.format(abs(r), ir_labels[i])

        return str

    def __repr__(self):
        ir_rep = self.get_ir_representation().values
        ir_rep = list_round(ir_rep)

        ir_labels = self.get_ir_representation().index

        txt = ''
        for i, r in enumerate(ir_rep):
            # print('>> ', np.add.reduce(ir_rep[:i]**2), 'r:', r)
            if np.add.reduce(np.square(ir_rep[:i])) > 0 and r > 0 and len(ir_rep[:i]) > 0:
                txt += '+'
            if r == 1:
                txt += ir_labels[i]
            elif r > 0:
                txt += '{}{}'.format(r, ir_labels[i])
        return txt

    def __add__(self, other):

        if self._group == other._group:
            return SymmetryObject(self._group,
                                  self._op_representation + other._op_representation)

        raise Exception('Incompatible point groups')

    def __rmul__(self, other):
        return self.__mul__(other)

    def __mul__(self, other):

        if isinstance(other, (float, int)):
            return SymmetryObject(self._group,
                                  self._op_representation * other)

        elif isinstance(other, SymmetryObject):
            mul_rep = self._op_representation * other._op_representation

            return SymmetryObject(self._group, mul_rep)
        else:
            raise Exception('Symmetry operation not possible')


class SymmetryMolecule(SymmetryObject):
    """
    Symmetry of molecular geometry.

    Computes the continuous symmetry measure (CSM) and irreducible
    representation decomposition of a molecular structure with respect
    to a given point group. Handles orientation optimization and
    atomic permutation assignment.
    """
    def __init__(self, group, coordinates, symbols, total_state=None, orientation_angles=None, center=None, permutation_set=None):
        """

        :param group: symmetry point group label (case-insensitive)
        :param coordinates: Nx3 array of atomic coordinates
        :param symbols: list of N atomic symbols
        :param total_state: pre-computed operator overlaps ``pd.Series``; if None, computed automatically
        :param orientation_angles: pre-computed Euler angles [pitch, yaw, roll] in degrees; if None, optimized automatically
        :param center: center of symmetry [x, y, z]; defaults to molecular centroid
        :param permutation_set: manual permutation mapping for group generators
        """

        self._setup_structure(coordinates, symbols, group, center, orientation_angles, permutation_set=permutation_set)

        if total_state is None:
            # m = self.measure_pos
            self._generate_permutation_set(self._angles)
            rotmol = R.from_euler('zyx', self._angles, degrees=True)
            self._operator_measures = []
            for operation in self._pg.operations:
                operator_measures = []
                for op in self._pg.get_sub_operations(operation.label):

                    # check if all atoms are collapsed in a point
                    if collapse_limit(self._coordinates):
                        operator_measures.append(1)
                        continue

                    overlap = op.get_measure_pos(self._coordinates, orientation=rotmol)
                    operator_measures.append(overlap)

                # print('operator measures', operator_measures)
                self._operator_measures.append(np.array(operator_measures))

            total_state = pd.Series(self._operator_measures, index=self._pg.op_labels)

        if not self.check_permutation_coherence and not collapse_limit(self.symmetrized_coordinates):
            warnings.warn('Fail to symmetrize structure. CSM may be incorrect', IncoherenceWarning)

        super().__init__(group, total_state)

    def _setup_structure(self, coordinates, symbols, group, center, orientation_angles, permutation_set=None):

        conf = Configuration()

        self._coordinates = np.array(coordinates)
        self._symbols = symbols
        self._pg = PointGroup(group)
        self._permutation_set = PermutationSet()

        if '_center' not in self.__dir__():
            self._center = center
            if self._center is None:
                self._center = np.average(self._coordinates, axis=0)

            self._coordinates = np.array([c - self._center for c in self._coordinates])

        # manual permutation
        if permutation_set is not None:
            if len(permutation_set) != len(self._pg.generators):
                raise Exception('permutation set incorrect. Number of permutation sets does not match number of generators')
            if len(permutation_set) > 0 and len(self._symbols) != len(permutation_set[0]):
                raise Exception('permutation set incorrect. Size of permutation set does not match number of atoms')

            self._permutation_set['all'] = {gen: perm for gen, perm in
                                            zip(self._pg.generators, permutation_set)}

        if orientation_angles is None:
            self._angles = self.get_orientation(fast_optimization=conf.fast_optimization, scan_step=conf.scan_steps)
        else:
            self._angles = orientation_angles

        self._generate_permutation_set(self._angles)

    def get_orientation(self, fast_optimization=True, scan_step=20, guess_angles=None):
        """
        get orientation angles for optimum orientation.
        Use full=False to orient perfect symmetric molecules. Use full=True to orient quasi symmetric molecules

        :param fast_optimization: if True use only a subset of symmetry elements (for exact symmetry objets)
        :param scan_step: step angle (deg) use for the preliminary scan
        :return: orientation angles list
        """

        hash_num = get_hash(self._coordinates, self._symbols, self._pg.label)
        if hash_num in cache_orientation:
            return cache_orientation[hash_num]

        # optimization functions
        def optimization_function_simple(angles):
            """
            This function uses only one operation of each type (described in the IR table).
            This approach works well when the molecule has a symmetry close to the group
            """
            self._generate_permutation_set(angles)
            rotmol = R.from_euler('zyx', angles, degrees=True)

            coor_measures = []
            for operation in self._pg.operations:
                coor_m = operation.get_measure_pos(self._coordinates, orientation=rotmol, normalized=False)
                coor_measures.append(coor_m)

            # get most symmetric IR value
            return -np.dot(coor_measures, self._pg.trans_matrix_inv[0])

        def optimization_function_full(angles):
            """
            This function uses all operations of the group and averages the overlap of equivalent operations
            """

            self._generate_permutation_set(angles)
            rotmol = R.from_euler('zyx', angles, degrees=True)

            operator_measures = []
            for operation in self._pg.operations:
                sub_operator_measures = []
                for op in self._pg.get_sub_operations(operation.label):
                    overlap = op.get_measure_pos(self._coordinates, orientation=rotmol)
                    sub_operator_measures.append(overlap)
                operator_measures.append(np.average(sub_operator_measures))

            # get most symmetric IR value
            return -np.dot(operator_measures, self._pg.trans_matrix_inv[0])

        # define if use simple function (faster) or full (slower)
        optimization_function = optimization_function_simple if fast_optimization else optimization_function_full

        # define better orientation for preliminar scan
        pai_angles = get_principal_axis_angles(self._coordinates)

        # preliminary scan
        if guess_angles is None:
            guess_angles = ref_value = None
            for angles in fibonacci_scan(scan_step):
                angles -= pai_angles
                value = optimization_function(angles)
                if ref_value is None or value < ref_value:
                    ref_value = value
                    guess_angles = angles

        result = minimize(optimization_function, guess_angles, method='CG')

        cache_orientation[hash_num] = result.x
        return cache_orientation[hash_num]

    def get_oriented_operations(self):
        import copy
        self._generate_permutation_set(self.orientation_angles)
        rotmol = R.from_euler('zyx', self.orientation_angles, degrees=True)

        operations_list = []
        for operation in self._pg.operations:
            for sub_operation in self._pg.get_sub_operations(operation.label):
                sub_operation = copy.deepcopy(sub_operation)
                sub_operation.apply_rotation(rotmol)
                operations_list.append(sub_operation)

        return operations_list

    def print_operations_info(self):
        from posym.permutation import Permutation

        print('\nOperations list (molecule orientation)'
              '\n--------------------------------------')
        for op in self.get_oriented_operations():
            # print('Operation object: ', op)
            print('label:', op.label)
            try:
                print('Order:', op.order)
                print('Exponent:', op.exp)
            except AttributeError:
                pass
            try:
                print('Axis:', op.axis)
            except AttributeError:
                pass

            print('permutation:', op.permutation)
            permutation = Permutation(op.permutation)
            print('orbits: ', permutation.get_orbits())

            print('Matrix representation:')
            print(np.round(op.matrix_representation, decimals=6))
            print()


    def get_equivalent_atoms(self):
        """
        Get groups of symmetry-equivalent atoms.

        Example:
            [[0, 1, 2], [3, 4], [5]]

        :return: List of lists containing symmetry-equivalent atom indices.
        :rtype: list[list[int]]
        """
        operations = self.get_oriented_operations()

        # Initialize disjoint sets
        n_atoms = len(operations[0].permutation)
        parent = list(range(n_atoms))

        def find(i):
            if parent[i] != i:
                parent[i] = find(parent[i])
            return parent[i]

        def union(i, j):
            root_i = find(i)
            root_j = find(j)

            if root_i != root_j:
                parent[root_i] = root_j

        # Merge atoms belonging to the same symmetry orbit
        for op in operations:
            permutation = op.permutation

            for i, j in enumerate(permutation):
                union(i, j)

        # Build equivalence classes
        equivalent_atoms = {}

        for i in range(n_atoms):
            root = find(i)
            equivalent_atoms.setdefault(root, []).append(i)

        return list(equivalent_atoms.values())

    def _generate_permutation_set(self, angles, force_reset=False):

        rotmol = R.from_euler('zyx', angles, degrees=True)
        dict_key = tuple(angles)

        if dict_key not in self._permutation_set or force_reset:

            if collapse_limit(self._coordinates):
                self._permutation_set[dict_key] = next(generate_permutation_set(self._pg.generators, self._symbols))
                return

            label_tolerance = Configuration().label_tolerance
            self._symbols_restricted = get_restricted_symbols(self._symbols, self._coordinates, tolerance=label_tolerance)

            # Hungarian algorithm (approximated)
            if Configuration().algorithm == 'hungarian':
                permutation_set = {}
                for gen in self._pg.generators:
                    rot_coor = rotmol.inv().apply(self._coordinates)
                    permutation_set[gen] = get_permutation_hungarian(gen.matrix_representation, rot_coor, self._symbols_restricted)
                self._permutation_set[dict_key] = permutation_set

            # Brute force algorithm (exact)
            elif Configuration().algorithm == 'exact':
                ir_rep_diff_max = -100

                class NotValidPermutation(Exception): pass

                for permutation_set in generate_permutation_set(self._pg.generators, self._symbols_restricted):

                    try:
                        operator_measures = []
                        for operation in self._pg.operations:
                            sub_operator_measures = []
                            for op in self._pg.get_sub_operations(operation.label):
                                if op.set_permutation_set(permutation_set, self._symbols) is None:
                                    raise NotValidPermutation

                                overlap = op.get_measure_pos(self._coordinates, orientation=rotmol)
                                sub_operator_measures.append(overlap)

                            operator_measures.append(np.average(sub_operator_measures))

                        ir_rep_diff = np.dot(operator_measures, self._pg.trans_matrix_inv[0])

                        if ir_rep_diff_max < ir_rep_diff:
                            ir_rep_diff_max = ir_rep_diff
                            self._permutation_set[dict_key] = permutation_set

                    except NotValidPermutation:
                        continue
            else:
                raise Exception('Permutation algorithm not recognized ')

        for operation in self._pg.operations:
            operation.set_permutation_set(self._permutation_set[dict_key], self._symbols, ignore_compatibility=True)
            for op in self._pg.get_sub_operations(operation.label):
                op.set_permutation_set(self._permutation_set[dict_key], self._symbols, ignore_compatibility=True)

    @property
    def measure_pos(self):
        """
        CSM of the geometry.

        Uses the same formula as :meth:`measure` but computes overlaps
        directly from the geometry rather than from the operator
        representation.

        :return: CSM value as a float
        """

        if collapse_limit(self._coordinates):
            return 0.0

        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        self._generate_permutation_set(self._angles)

        operator_measures = []
        for operation in self._pg.operations:
            sub_operator_measures = []
            for op in self._pg.get_sub_operations(operation.label):
                overlap = op.get_measure_pos(self._coordinates, orientation=rotmol)
                sub_operator_measures.append(overlap)

            operator_measures.append(np.average(sub_operator_measures))

        # get most symmetric IR value
        ir_rep_diff = np.dot(operator_measures, self._pg.trans_matrix_inv[0])

        # return csm
        return 100 * (1 - ir_rep_diff)

    @property
    def check_permutation_coherence(self, tolerance=0.95):
        """
        check coherence of the permutation by checking the symmetry measure of
        the symmetrized structure.  This function only checks the symmetrized structure.
        The measure may still be correct.

        :param tolerance: tolenrece value for the final overlap measure of the structure
        :return: True or False
        """

        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        operator_measures = []
        for operation in self._pg.operations:
            sub_operator_measures = []
            for op in self._pg.get_sub_operations(operation.label):
                if collapse_limit(self._coordinates):
                    sub_operator_measures.append(1)
                    continue

                overlap = op.get_measure_pos(self.symmetrized_coordinates, orientation=rotmol)
                sub_operator_measures.append(overlap)

            operator_measures.append(np.average(sub_operator_measures))

        # get most symmetric IR value
        ir_rep_diff = np.dot(operator_measures, self._pg.trans_matrix_inv[0])

        return ir_rep_diff > tolerance

    @property
    def opt_coordinates(self):
        """
        Coordinates in the reference frame of the point group: centred on the
        symmetry center and rotated so the symmetry elements match the
        character table (main axis along z).
        """
        rotmol = R.from_euler('zyx', self._angles, degrees=True)
        return rotmol.inv().apply(self._coordinates)

    @property
    def symmetrized_coordinates(self):

        self._generate_permutation_set(self._angles)
        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        structure_list = []
        for op in self._pg.all_operations:
            structure = op.get_operated_coordinates(self._coordinates, orientation=rotmol)
            structure_list.append(structure)

        return np.average(structure_list, axis=0)

    @property
    def orientation_angles(self):
        """
        Optimal Euler angles for symmetry alignment.

        :return: list of 3 floats [pitch, yaw, roll] in degrees
        """
        return self._angles

    @property
    def center(self):
        """
        Center of the symmetry group.

        :return: [x, y, z] as a ``np.ndarray``
        """
        return self._center


class SymmetryNormalModes(SymmetryMolecule):
    """
    Get symmetry of the normal modes.

    Determines the symmetry representation of vibrational normal
    modes for a given molecular geometry. The total representation (sum of
    all mode symmetries) equals the vibrational component of :math:`\\Gamma_{3N}`.
    """
    def __init__(self, group, coordinates, modes, symbols, orientation_angles=None, center=None):
        """

        :param group: symmetry point group
        :param coordinates: atomic coordinates (Nx3 array)
        :param modes: list of normal modes, each a list of N 3D displacement vectors
        :param symbols: list of atomic symbols
        :param orientation_angles: Euler angles [pitch, yaw, roll] in degrees
        :param center: center of symmetry group [x, y, z]
        """

        self._setup_structure(coordinates, symbols, group, center, orientation_angles)

        self._modes = modes

        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        # mode
        self._mode_measures = []
        for operation in self._pg.operations:
            mode_measures = []
            for op in self._pg.get_sub_operations(operation.label):
                mode_m = op.get_measure_modes(self._modes, orientation=rotmol)
                mode_measures.append(mode_m)

            mode_measures = np.array(mode_measures)
            self._mode_measures.append(mode_measures)

        # total
        mode_measures_total = []
        for op in self._mode_measures:
            op_list = []
            for m in op:
                op_list.append(sum(m))
            mode_measures_total.append(op_list)

        # reshape mode measures
        reshaped_modes_measures = []
        for m in range(len(self._mode_measures[0].T)):
            reshaped_modes_measures.append([k[:, m] for k in self._mode_measures])

        self._mode_measures = reshaped_modes_measures

        total_state = pd.Series(mode_measures_total, index=self._pg.op_labels)

        super().__init__(group, self._coordinates, self._symbols, total_state, self._angles, [0, 0, 0])

    def get_state_mode(self, n):
        return SymmetryObject(group=self._group, rep=pd.Series(self._mode_measures[n],
                                                               index=self._pg.op_labels))

    def get_number_of_modes(self):
        return len(self._mode_measures)


class SymmetryNormalModesProjection(SymmetryMolecule):
    """
    Get symmetry of the normal modes subspace projection.

    Determines the symmetry representation of the subspace span by the vibrational normal
    modes for a given molecular geometry.
    """
    def __init__(self, group, coordinates, modes, symbols, orientation_angles=None, center=None):
        """

        :param group: symmetry point group
        :param coordinates: atomic coordinates (Nx3 array)
        :param modes: list of normal modes, each a list of N 3D displacement vectors
        :param symbols: list of atomic symbols
        :param orientation_angles: Euler angles [pitch, yaw, roll] in degrees
        :param center: center of symmetry group [x, y, z]
        """

        self._setup_structure(coordinates, symbols, group, center, orientation_angles)

        self._modes = modes

        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        # mode proj
        self._mode_proj_measures = []
        for operation in self._pg.operations:
            mode_measures = []
            for op in self._pg.get_sub_operations(operation.label):
                mode_m = op.get_measure_modes_proj(self._modes, orientation=rotmol)
                mode_measures.append(mode_m)

            mode_measures = np.array(mode_measures)
            self._mode_proj_measures.append(mode_measures)

        # reshape mode measures
        reshaped_mode_proj_measures = []
        for m in range(len(self._mode_proj_measures[0].T)):
            reshaped_mode_proj_measures.append([k[:, m] for k in self._mode_proj_measures])

        self._mode_proj_measures = reshaped_mode_proj_measures

        # full projection
        mode_measures_total = []
        for operation in self._pg.operations:
            mode_measures = []
            for op in self._pg.get_sub_operations(operation.label):
                mode_m = op.get_measure_full_proj(self._modes, orientation=rotmol)
                mode_measures.append(mode_m)

            mode_measures_total.append(mode_measures)

        total_state = pd.Series(mode_measures_total, index=self._pg.op_labels)

        super().__init__(group, self._coordinates, self._symbols, total_state, self._angles, [0, 0, 0])

    def get_state_mode_proj(self, n):
        return SymmetryObject(group=self._group, rep=pd.Series(self._mode_proj_measures[n],
                                                               index=self._pg.op_labels))
    def get_number_of_modes(self):
        return len(self._mode_proj_measures)


class SymmetryAtomDisplacements(SymmetryMolecule):
    """
    Symmetry of all atomic displacements (Gamma_3N).

    Computes the total representation of 3N atomic displacements, which
    equals the sum of symmetries of translation, rotation, and all normal
    modes: :math:`\\Gamma_{3N} = \\Gamma_{\\text{trans}} + \\Gamma_{\\text{rot}} + \\Gamma_{\\text{vib}}`
    """
    def __init__(self, group, coordinates, symbols, orientation_angles=None):
        """

        :param group: symmetry group
        :param coordinates: atomic coordinates
        :param symbols: atomic symbols
        :param orientation_angles: list of 3 Euler angles [pitch, yaw, roll]
        """

        self._setup_structure(coordinates, symbols, group, None, orientation_angles)

        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        trans_rots = []
        for label in self._pg.ir_table.rotations + self._pg.ir_table.translations:
            trans_rots.append(self._pg.ir_table[label].values)

        trans_rots = np.sum(trans_rots, axis=0)

        self._mode_measures = []
        for operation in self._pg.operations:
            mode_measures = []
            for op in self._pg.get_sub_operations(operation.label):
                measure_xyz = op.get_measure_xyz(orientation=rotmol)
                measure_atom = op.get_measure_atom()
                mode_measures.append(measure_xyz * measure_atom)

            mode_measures = np.array(mode_measures)
            self._mode_measures.append(mode_measures)

        self._mode_measures = np.array(self._mode_measures, dtype=object).flatten() - trans_rots
        total_state = pd.Series(self._mode_measures, index=self._pg.op_labels)
        super().__init__(group, self._coordinates, self._symbols, total_state, self._angles, [0, 0, 0])


class SymmetryAdaptedCoordinates(SymmetryMolecule):
    """
    Symmetry-adapted coordinates (SALCs) from projection operators.

    Generates symmetry-adapted linear combinations of atomic displacements
    using the projection operator technique. Only supported for Abelian
    point groups where all irreducible representations are one-dimensional.
    """
    def __init__(self, group, coordinates, symbols, orientation_angles=None):
        """

        :param group: symmetry group
        :param coordinates: atomic coordinates
        :param symbols: atomic symbols
        :param orientation_angles: list of 3 Euler angles [pitch, yaw, roll]
        """

        self._setup_structure(coordinates, symbols, group, None, orientation_angles)

        if not self._pg.is_abelian:
            raise Exception('Not implemented for non-Abelian groups')

        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        self._modes = []
        self._op_overlaps = []
        for traces_vector in self._pg.trans_matrix.T:
            projection = np.zeros((3 * len(coordinates), len(coordinates), 3))
            for operation, trace in zip(self._pg.operations, traces_vector):
                projection += trace * operation.get_displacements_projection(orientation=rotmol)

            def linear_indepedent(vect):
                for m in self._modes:
                    dot = np.abs(np.abs(np.dot(m.flatten(), vect.flatten())) - 1)
                    if dot < 1e-5:
                        return False
                return True

            for m in projection:
                norm = np.linalg.norm(m.flatten())
                if abs(norm) > 1e-5 and linear_indepedent(m/norm):
                    self._modes.append(m/norm)
                    self._op_overlaps.append(traces_vector)

        total_state = pd.Series(np.sum(self._op_overlaps, axis=0), index=self._pg.op_labels)
        super().__init__(group, self._coordinates, self._symbols, total_state, self._angles, [0, 0, 0])

    def get_symmetry_adapted_coordinates(self):
        return np.array(self._modes).tolist()

    def get_state_mode(self, n):
        return SymmetryObject(group=self._group, rep=pd.Series(self._op_overlaps[n],
                                                               index=self._pg.op_labels))

    def get_number_of_modes(self):
        return len(self._op_overlaps)


class SymmetryGaussianLinear(SymmetryMolecule):
    """
    Symmetry from a function defined in a Gaussian basis.

    Determines the irreducible representation of a molecular orbital
    or general function expressed as a :class:`BasisFunction`. The symmetry
    assignment is based on the overlap :math:`\\langle \\psi | \\hat{R} \\psi \\rangle`
    under each symmetry operation.
    """
    def __init__(self, group, function, orientation_angles=None, center=None):
        """

        :param group: symmetry group
        :param function: the function as a :class:`BasisFunction` object
        :param orientation_angles: list of 3 Euler angles [pitch, yaw, roll]
        :param center: center of symmetry group [x, y, z]
        """

        symbols, coordinates = function.get_environment_centers()

        self._setup_structure(coordinates, symbols, group, center, orientation_angles)

        self._function = function.copy()
        self._function.apply_translation(-np.array(self._center)*ANGS_TO_AU)

        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        # pack the primitives once and compute <f | R f> in C for every operation
        packed = _pack_primitives(self._function.primitive_gaussians)
        coefficients = np.asarray(self._function.coefficients, dtype=float)

        def get_overlap(matrix):
            return _function_overlap(packed, coefficients, packed, coefficients, matrix)

        self._self_similarity = get_overlap(np.identity(3))

        self._operator_measures = []
        for operation in self._pg.operations:
            operator_measures = []
            for op in self._pg.get_sub_operations(operation.label):
                overlap = get_overlap(op._get_transformation_matrix(rotmol))
                operator_measures.append(overlap/self._self_similarity)

            self._operator_measures.append(np.array(operator_measures))

        total_state = pd.Series(self._operator_measures, index=self._pg.op_labels)
        super().__init__(group, self._coordinates, self._symbols, total_state, self._angles, [0, 0, 0])

    @property
    def self_similarity(self):
        return self._self_similarity


class SymmetrySingleDeterminant(SymmetryMolecule):
    """
    Symmetry from a single-determinant wave function.

    Computes the irreducible representation of a Slater determinant
    from a set of occupied alpha and beta spin-orbitals. Uses the
    determinant of the orbital overlap matrix under each symmetry
    operation.
    """
    def __init__(self, group, alpha_orbitals, beta_orbitals, orientation_angles=None, center=None):
        """

        :param group: symmetry group
        :param alpha_orbitals: list of alpha :class:`BasisFunction` orbitals
        :param beta_orbitals: list of beta :class:`BasisFunction` orbitals
        :param orientation_angles: list of 3 Euler angles [pitch, yaw, roll]
        :param center: center of symmetry group [x, y, z]
        """

        # generate copy to not modify original orbitals
        alpha_orbitals = [f.copy() for f in alpha_orbitals]
        beta_orbitals = [f.copy() for f in beta_orbitals]

        function = BasisFunction([], [])
        for f in alpha_orbitals:
            function = function + f
        for f in beta_orbitals:
            function = function + f

        symbols, coordinates = function.get_environment_centers()

        self._setup_structure(coordinates, symbols, group, center, orientation_angles)

        data_set = set(list(alpha_orbitals) + list(beta_orbitals))
        for f in data_set:
            f.apply_translation(-np.array(self._center)*ANGS_TO_AU)

        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        def get_overlaps(orbitals):

            # overlap matrices <orbital_j | R orbital_i> / (<i|i> <j|j>) of every sub-operation,
            # grouped by operation class
            overlaps_classes = _get_normalized_overlaps(orbitals, self._pg, rotmol)

            operator_overlaps = []
            for k in range(self._pg.n_ir):
                multi_over = [np.linalg.det(matrix) for matrix in overlaps_classes[k]]
                operator_overlaps.append(np.array(multi_over, dtype=float))

            return operator_overlaps

        if len(alpha_orbitals) > 0 and len(beta_orbitals) > 0:

            operator_overlaps_alpha = get_overlaps(alpha_orbitals)
            operator_overlaps_beta = get_overlaps(beta_orbitals)

            total_state = pd.Series(operator_overlaps_alpha, index=self._pg.op_labels) * \
                          pd.Series(operator_overlaps_beta, index=self._pg.op_labels)

            super().__init__(group, self._coordinates, self._symbols, total_state, self._angles, [0, 0, 0])

        elif len(alpha_orbitals) > 0:

            operator_overlaps_alpha = get_overlaps(alpha_orbitals)
            total_state = pd.Series(operator_overlaps_alpha, index=self._pg.op_labels)
            super().__init__(group, self._coordinates, self._symbols, total_state, self._angles, [0, 0, 0])

        elif len(beta_orbitals) > 0:

            operator_overlaps_beta = get_overlaps(beta_orbitals)
            total_state = pd.Series(operator_overlaps_beta, index=self._pg.op_labels)
            super().__init__(group, self._coordinates, self._symbols, total_state, self._angles, [0, 0, 0])


class SymmetryMultiDeterminant(SymmetryMolecule):
    """
    Symmetry from a multi-determinant (CI) wave function.

    Computes the irreducible representation of a configuration
    interaction wave function defined as a linear combination
    of Slater determinants with given amplitudes and occupation patterns.
    """
    def __init__(self, group, orbitals, configurations, orientation_angles=None, center=None):
        """

        :param group: symmetry group
        :param orbitals: list of :class:`BasisFunction` molecular orbitals
        :param configurations: list of dicts with ``'amplitude'`` (float) and
                               ``'occupations'`` (dict with ``'alpha'`` and ``'beta'``
                               occupation lists of 0s and 1s)
        :param orientation_angles: list of 3 Euler angles [pitch, yaw, roll]
        :param center: center of symmetry group [x, y, z]
        """
        # generate copy to not modify original orbitals
        orbitals = [f.copy() for f in orbitals]

        function = BasisFunction([], [])
        for f in orbitals:
            function = function + f

        symbols, coordinates = function.get_environment_centers()
        self._setup_structure(coordinates, symbols, group, center, orientation_angles)

        for f in orbitals:
            f.apply_translation(-np.array(self._center)*ANGS_TO_AU)

        rotmol = R.from_euler('zyx', self._angles, degrees=True)

        def set_linear_combination(overlaps_matrix, configurations):

            def get_sub_matrix(occupations1, occupations2):
                cmat = overlaps_matrix.copy()
                n = len(occupations1)
                for i, (c1, c2) in enumerate(zip(occupations1[::-1], occupations2[::-1])):
                    if c1 == 0:
                        cmat = np.delete(cmat, n - i - 1, 0)
                    if c2 == 0:
                        cmat = np.delete(cmat, n - i - 1, 1)
                return cmat

            overlap = 0
            for i, conf1 in enumerate(configurations):
                for j, conf2 in enumerate(configurations):
                    new_matrix_alpha = get_sub_matrix(conf1['occupations']['alpha'], conf2['occupations']['alpha'])
                    overlap_alpha = np.linalg.det(new_matrix_alpha)

                    new_matrix_beta = get_sub_matrix(conf1['occupations']['beta'], conf2['occupations']['beta'])
                    overlap_beta = np.linalg.det(new_matrix_beta)

                    overlap += overlap_alpha * overlap_beta * conf1['amplitude']*conf2['amplitude']
            return overlap

        def get_overlaps(orbitals, configurations):

            # overlap matrices <orbital_j | R orbital_i> / (<i|i> <j|j>) of every sub-operation,
            # grouped by operation class
            overlaps_classes = _get_normalized_overlaps(orbitals, self._pg, rotmol)

            operator_overlaps = []
            for k in range(self._pg.n_ir):
                multi_over = [set_linear_combination(matrix, configurations) for matrix in overlaps_classes[k]]
                operator_overlaps.append(np.array(multi_over, dtype=float))

            return operator_overlaps

        operator_overlaps = get_overlaps(orbitals, configurations)
        total_state = pd.Series(operator_overlaps, index=self._pg.op_labels)
        super().__init__(group, self._coordinates, self._symbols, total_state, self._angles, center=[0, 0, 0])


if __name__ == '__main__':

    from posym.algebra import norm
    from posym.config import Configuration

    Configuration().algorithm = 'exact'
    Configuration().label_tolerance = 0.1

    coordinates = [[-0.7560,    0.0000,    0.0000],
                   [ 0.7560,    0.0000,    0.0000],
                   [-4.1404,    0.6586,    0.7845],
                   [-1.1404,    0.3501,   -0.9626],
                   [-1.1405,   -1.0087,    0.1781],
                   [ 1.1404,   -0.3501,    0.9626],
                   [ 1.1405,    1.0087,   -0.1781],
                   [ 4.1404,   -0.6586,   -0.7845]]

    symbols = ['C','C','H','H','H','H','H','H']

    #coordinates = [[ 0.000000000+00,  0.000000000+00,  2.40297090e-01],
    #               [-1.43261539e+00, -1.75444785e-16, -9.61188362e-01],
    #               [ 1.43261539e+00,  1.75444785e-16, -9.61188362e-01],
    #               [0, 1, 0]]

    #symbols = ['O', 'H', 'H', 'H']

    sm = SymmetryAtomDisplacements('C2h', coordinates, symbols, orientation_angles=[0, 0, 0])
    print(sm.get_point_group())
    print(sm)
    mb = SymmetryMolecule('C2h', coordinates, symbols, orientation_angles=[-90, 0.0, 109.987640])
    print('CSM: ', mb.measure)
    print('Coor measure: ', mb, '(', norm(mb), ')')
    # print(mb._symbols_restricted)
