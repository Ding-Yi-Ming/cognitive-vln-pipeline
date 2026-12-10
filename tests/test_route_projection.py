"""A fast unbounded route projector must preserve the previous geometric evidence."""
import unittest

import numpy as np

from cognitive_vln.reasoning.map import _prepared_projection, project_on_path


class RouteProjectionTests(unittest.TestCase):
    def test_exact_projected_point_and_arc(self):
        rng = np.random.default_rng(173)
        paths = [
            [[0., 0., 0.], [0., 0., 0.], [0., 2., 0.], [1., 2., 0.], [0., 2., 0.]],
            [[0., 0., 0.], [2., 0., 0.], [0., 1., 0.], [2., 1., 0.]],
            *[rng.normal(size=(25, 3)).tolist() for _ in range(20)],
        ]
        for path in paths:
            prepared = _prepared_projection(path)
            for point in rng.normal(size=(25, 3)).tolist() + path:
                for height_aware in (False, True):
                    self.assertEqual(
                        prepared(point, height_aware=height_aware),
                        project_on_path(path, point, height_aware=height_aware),
                    )

    def test_float32_retains_previous_arithmetic(self):
        path = np.asarray([[0., 0., 0.], [1.3, 2.1, 3.4]], dtype=np.float32).tolist()
        for point in ([.2, .3, .4], [1., 2., 3.]):
            self.assertEqual(_prepared_projection(path)(point), project_on_path(path, point))
        array_path = [np.asarray(x, dtype=np.float32) for x in path]
        point = np.asarray([.2, .3, .4], dtype=np.float32)
        self.assertEqual(_prepared_projection(array_path)(point)[:3],
                         project_on_path(array_path, point)[:3])


if __name__ == "__main__":
    unittest.main()
