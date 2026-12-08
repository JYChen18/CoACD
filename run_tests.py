import trimesh
import os
import glob
import coacd
import numpy
import unittest


class TestExamples(unittest.TestCase):
    @staticmethod
    def single(input_file):

        def _test(self: 'TestExamples'):
            coacd.set_log_level("warn")
            mesh = trimesh.load(input_file, force="mesh")
            mesh = coacd.Mesh(mesh.vertices, mesh.faces)
            self.assertLessEqual(len(coacd.run_coacd(mesh)), 1000)

        return _test

    def test_source_points_in_input_coordinates(self):
        vertices = numpy.array([
            [1.2, -2.1, 3.6], [1.9, -2.0, 3.65],
            [1.25, -1.7, 3.51], [1.31, -1.96, 3.98],
        ])
        faces = numpy.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
        mesh = coacd.Mesh(vertices, faces)
        groups = coacd.run_coacd_source_points(mesh, preprocess_mode="off", pca=True)
        self.assertEqual(len(groups), 1)
        distances = numpy.linalg.norm(groups[0][:, None] - vertices, axis=2)
        self.assertEqual(groups[0].shape, vertices.shape)
        numpy.testing.assert_allclose(distances.min(axis=1), 0, atol=1e-12)
        numpy.testing.assert_allclose(distances.min(axis=0), 0, atol=1e-12)

        with self.assertRaisesRegex(RuntimeError, "threshold"):
            coacd.run_coacd_source_points(mesh, threshold=2)

    def test_source_points_follow_final_merge_groups(self):
        model = trimesh.load("examples/SnowFlake.obj", force="mesh")
        mesh = coacd.Mesh(model.vertices, model.faces)
        options = dict(threshold=0.12, resolution=1000, mcts_iterations=75,
                       preprocess_mode="off", seed=0)
        split = coacd.run_coacd_source_points(mesh, merge=False, **options)
        merged = coacd.run_coacd_source_points(mesh, max_convex_hull=1, **options)
        self.assertGreater(len(split), 1)
        self.assertEqual(len(merged), 1)
        numpy.testing.assert_array_equal(
            numpy.unique(merged[0], axis=0),
            numpy.unique(numpy.concatenate(split), axis=0),
        )

    @unittest.skip
    def test_deterministic(self):
        mesh = trimesh.load('examples/SnowFlake.obj', force="mesh")
        coacd.set_log_level("debug")
        mesh = coacd.Mesh(mesh.vertices, mesh.faces)
        acd1 = coacd.run_coacd(mesh, merge=False, seed=1337)
        acd2 = coacd.run_coacd(mesh, merge=False, seed=1337)
        self.assertEqual(len(acd1), len(acd2))
        acd1 = sorted(acd1, key=lambda x: (len(x[0]), len(x[1]), x[0].sum()))
        acd2 = sorted(acd2, key=lambda x: (len(x[0]), len(x[1]), x[0].sum()))
        for (v1, t1), (v2, t2) in zip(acd1, acd2):
            self.assertEqual(len(v1), len(v2))
            self.assertEqual(len(t1), len(t2))
        for (v1, t1), (v2, t2) in zip(acd1, acd2):
            self.assertTrue(numpy.allclose(numpy.sort(v1), numpy.sort(v2)))
            self.assertTrue(numpy.allclose(numpy.sort(t1), numpy.sort(t2)))


for f in glob.glob("examples/*.obj"):
    setattr(TestExamples, f'test_{os.path.splitext(os.path.basename(f))[0].lower()}', TestExamples.single(f))


if __name__ == '__main__':
    unittest.main()
