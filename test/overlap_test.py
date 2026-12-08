"""
Compare the C overlap kernel (posym.integrals._function_overlap and _primitive_overlap_matrix)
with the original Python path, (f2 * f1.copy().apply_linear_transformation(M)).integrate.
"""
from posym import PointGroup, _get_normalized_overlaps
from posym.basis import PrimitiveGaussian, BasisFunction, _pack_primitives, _transformed_overlap
from posym.integrals import _primitive_overlap_matrix
from posym.operations.identity import Identity
from posym.operations.inversion import Inversion, inversion
from posym.operations.rotation import Rotation, rotation
from posym.operations.reflection import Reflection, reflection
from posym.operations.irotation import ImproperRotation
from posym.tools import get_basis_set, build_orbital, build_density
from scipy.spatial.transform import Rotation as R
import unittest
import numpy as np


def transformed(function, matrix):
    """M function, with the original Python path"""
    function = function.copy()
    function.apply_linear_transformation(matrix)
    return function


def old_overlap(function_bra, function_ket, matrix):
    """<function_bra | M function_ket> computed with the original Python path"""
    return (function_bra * transformed(function_ket, matrix)).integrate


def shell(shell_type, exponents, coefficients, p_coefficients=None):
    return {'shell_type': shell_type, 'p_exponents': exponents, 'con_coefficients': coefficients,
            'p_con_coefficients': p_coefficients or [0.0] * len(exponents)}


def get_test_basis(heavy_shells, light_shells):
    """basis set of one heavy and two light atoms, away from the origin and from any symmetry element"""
    basis = {'name': 'test', 'primitive_type': 'gaussian',
             'atoms': [{'symbol': 'N', 'shells': heavy_shells},
                       {'symbol': 'H', 'shells': light_shells},
                       {'symbol': 'H', 'shells': light_shells}]}
    coordinates = [[0.3, -0.2, 0.5], [1.5, 0.4, -0.3], [-1.1, 0.9, 0.2]]
    return get_basis_set(coordinates, basis, use_angstrom=False)


class OverlapTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # every shell type: Cartesian (s, sp, p, d, f) and spherical (d_, f_)
        heavy = [shell('s', [5.0, 1.2], [0.4, 0.7]),
                 shell('sp', [2.1, 0.5], [-0.1, 0.9], [0.3, 0.8]),
                 shell('d', [0.9], [1.0]), shell('d_', [0.7], [1.0]),
                 shell('f', [0.8], [1.0]), shell('f_', [0.6], [1.0])]
        light = [shell('s', [3.4, 0.6], [0.3, 0.8]), shell('p', [1.1], [1.0])]
        cls.basis = get_test_basis(heavy, light)

        # smaller basis for the more expensive comparisons (densities, determinants)
        cls.small_basis = get_test_basis([shell('s', [1.2], [1.0]), shell('p', [0.9], [1.0]), shell('d', [0.8], [1.0])],
                                         [shell('s', [0.6], [1.0])])

        rng = np.random.default_rng(7)
        rotation_matrix = R.random(random_state=11).as_matrix()
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        reflection_matrix = np.identity(3) - 2 * np.outer(normal, normal)

        cls.matrices = {'identity': np.identity(3),
                        'rotation': rotation_matrix,
                        'reflection': reflection_matrix,
                        'improper_rotation': np.dot(reflection_matrix, rotation_matrix),
                        'inversion': -np.identity(3)}
        cls.rng = rng

    def assertOverlap(self, new, old, scale, msg=None):
        self.assertTrue(np.isclose(new, old, rtol=1e-10, atol=1e-10 * scale),
                        '{}: {} != {}'.format(msg, new, old))

    def test_basis_functions(self):
        # every basis function with itself, and with a function of every other shell
        for name, matrix in self.matrices.items():
            for i, function_1 in enumerate(self.basis):
                transformed_1 = transformed(function_1, matrix)
                for function_2 in self.basis[i::7]:
                    scale = np.sqrt((function_1 * function_1).integrate * (function_2 * function_2).integrate)
                    self.assertOverlap(_transformed_overlap(function_2, function_1, matrix),
                                       (function_2 * transformed_1).integrate, scale,
                                       msg='{} {} {}'.format(name, function_1, function_2))

    def test_orbitals(self):
        coefficients = self.rng.normal(size=(2, len(self.basis)))
        orbital_1, orbital_2 = [build_orbital(self.basis, c) for c in coefficients]
        scale = np.sqrt((orbital_1 * orbital_1).integrate * (orbital_2 * orbital_2).integrate)
        for name, matrix in self.matrices.items():
            transformed_1 = transformed(orbital_1, matrix)
            self.assertOverlap(_transformed_overlap(orbital_2, orbital_1, matrix),
                               (orbital_2 * transformed_1).integrate, scale, msg=name)
            self.assertOverlap(_transformed_overlap(orbital_1, orbital_1, matrix),
                               (orbital_1 * transformed_1).integrate, scale, msg=name)

    def test_density(self):
        basis = [self.small_basis[i] for i in (0, 2, 4, 7, 10, 11)]  # s, p, d on N and s on H
        density_matrix = self.rng.normal(size=(len(basis), len(basis)))
        density = build_density(basis, density_matrix + density_matrix.T)
        scale = (density * density).integrate
        for name, matrix in self.matrices.items():
            self.assertOverlap(_transformed_overlap(density, density, matrix),
                               old_overlap(density, density, matrix), scale, msg=name)

    def test_primitive_overlap_matrix(self):
        primitives = [primitive for function in self.basis[::3] for primitive in function.primitive_gaussians]
        functions = [BasisFunction([primitive], [1.0]) for primitive in primitives]
        packed = _pack_primitives(primitives)
        for name, matrix in self.matrices.items():
            overlaps = _primitive_overlap_matrix(packed, packed, matrix)
            self.assertEqual(overlaps.shape, (len(primitives), len(primitives)))
            for b, function_b in enumerate(functions):
                transformed_b = transformed(function_b, matrix)
                for a, function_a in enumerate(functions):
                    self.assertOverlap(overlaps[a, b], (function_a * transformed_b).integrate, 1.0,
                                       msg='{} {} {}'.format(name, a, b))

    def test_get_overlap_func(self):
        # public operation interface: get_overlap_func(f1, f2, orientation) = <f2 | R f1>
        coefficients = self.rng.normal(size=(2, len(self.small_basis)))
        function_1, function_2 = [build_orbital(self.small_basis, c) for c in coefficients]
        scale = np.sqrt((function_1 * function_1).integrate * (function_2 * function_2).integrate)

        axis = np.array([0.2, -0.5, 1.0])
        axis /= np.linalg.norm(axis)
        for orientation in [None, R.from_euler('zyx', [30, -50, 70], degrees=True)]:
            rotated_axis = axis if orientation is None else orientation.apply(axis)
            cases = [(Identity('E'), np.identity(3)),
                     (Inversion('i'), inversion()),
                     (Rotation('C3', axis, order=3, exp=2), rotation(4 * np.pi / 3, rotated_axis)),
                     (Reflection('s', axis), reflection(rotated_axis)),
                     (ImproperRotation('S4', axis, order=4, exp=1),
                      np.dot(reflection(rotated_axis), rotation(np.pi / 2, rotated_axis)))]

            for operation, matrix in cases:
                self.assertOverlap(operation.get_overlap_func(function_1, function_2, orientation=orientation),
                                   old_overlap(function_2, function_1, matrix), scale,
                                   msg='{} {}'.format(operation.label, orientation))

    def test_determinant_overlaps(self):
        # normalized orbital overlap matrices used by SymmetrySingleDeterminant and SymmetryMultiDeterminant
        coefficients = self.rng.normal(size=(3, len(self.small_basis)))
        orbitals = [build_orbital(self.small_basis, c) for c in coefficients]
        point_group = PointGroup('c3v')
        orientation = R.from_euler('zyx', [10, 40, -20], degrees=True)

        overlaps_classes = _get_normalized_overlaps(orbitals, point_group, orientation)
        self.assertEqual(len(overlaps_classes), len(point_group.operations))

        for operation, overlaps in zip(point_group.operations, overlaps_classes):
            sub_operations = point_group.get_sub_operations(operation.label)
            self.assertEqual(len(overlaps), len(sub_operations))
            for op, matrix in zip(sub_operations, overlaps):
                transformation = op._get_transformation_matrix(orientation)
                for i, a_orb in enumerate(orbitals):
                    transformed_a = transformed(a_orb, transformation)
                    for j, b_orb in enumerate(orbitals):
                        self_similarity = (a_orb * a_orb).integrate * (b_orb * b_orb).integrate
                        reference = (b_orb * transformed_a).integrate / self_similarity
                        self.assertOverlap(matrix[i, j], reference, 1.0,
                                           msg='{} {} {}'.format(op.label, i, j))

    def test_empty_function(self):
        function = BasisFunction([PrimitiveGaussian(alpha=1.0, l=[1, 2, 0], center=[0.3, 0.0, 1.0])], [1.0])
        empty = BasisFunction([], [])
        self.assertEqual(_transformed_overlap(empty, function, np.identity(3)), 0.0)
        self.assertEqual(_transformed_overlap(function, empty, np.identity(3)), 0.0)

    def test_exponent_out_of_range(self):
        poly_coeff = np.zeros((33, 1, 1))
        poly_coeff[32, 0, 0] = 1.0  # x^32, beyond the 31 supported per axis
        function = BasisFunction([PrimitiveGaussian(alpha=1.0, poly_coeff=poly_coeff, normalize=False)], [1.0])
        with self.assertRaises(ValueError):
            _transformed_overlap(function, function, np.identity(3))


if __name__ == '__main__':
    unittest.main()
