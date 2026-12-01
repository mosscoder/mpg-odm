import unittest
import os
import shutil
import tempfile
from unittest import mock
from opendm.osfm import get_submodel_argv, get_submodel_args_dict, OSFMContext
from opendm import config

class TestOSFM(unittest.TestCase):
    def setUp(self):
        pass

    def test_get_submodel_argv(self):
        # Base
        args = config.config(["--project-path", "/datasets"])
        
        self.assertEqual(get_submodel_argv(args)[1:], 
            ['--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report'])
        self.assertEqual(get_submodel_argv(args, "/submodels", "submodel_0000")[1:], 
            ['--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report', '--project-path', '/submodels', 'submodel_0000'])        

        # Base + project name
        args = config.config(["--project-path", "/datasets", "brighton"])
        self.assertEqual(get_submodel_argv(args)[1:], 
            ['--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report'])
        self.assertEqual(get_submodel_argv(args, "/submodels", "submodel_0000")[1:], 
            ['--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report', '--project-path', '/submodels', 'submodel_0000'])        

        # Project name + base
        args = config.config(["brighton", "--project-path", "/datasets"])
        self.assertEqual(get_submodel_argv(args)[1:], 
            ['--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report'])
        self.assertEqual(get_submodel_argv(args, "/submodels", "submodel_0000")[1:], 
            ['--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report', '--project-path', '/submodels', 'submodel_0000'])        

        # Crop
        args = config.config(["brighton", "--project-path", "/datasets", "--crop", "0"])
        self.assertEqual(get_submodel_argv(args)[1:], 
            ['--crop', '0.015625', '--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report'])
        self.assertEqual(get_submodel_argv(args, "/submodels", "submodel_0000")[1:], 
            ['--crop', '0.015625', '--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report', '--project-path', '/submodels', 'submodel_0000'])        

        # With sm-cluster, pc-csv and others
        args = config.config(["--project-path", "/datasets", "--split", "200", "--pc-csv"])
        self.assertEqual(get_submodel_argv(args)[1:], 
            ['--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report'])
        self.assertEqual(get_submodel_argv(args, "/submodels", "submodel_0000")[1:], 
            ['--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report', '--project-path', '/submodels', 'submodel_0000'])        

        # Cameras JSON
        args = config.config(["--project-path", "/datasets", "--cameras", os.path.join(os.path.dirname(os.path.realpath(__file__)), "assets", "sample.json")])
        self.assertEqual(get_submodel_argv(args)[1:], 
            ['--cameras', '{"test": "1"}', '--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report'])
        
        # Camera JSON string
        args = config.config(["--project-path", "/datasets", "--cameras", '{"test": "1"}'])
        self.assertEqual(get_submodel_argv(args)[1:], 
            ['--cameras', '{"test": "1"}', '--orthophoto-cutline', '--dem-euclidean-map', '--skip-3dmodel', '--skip-report'])
    
    def test_get_submodel_argv_dict(self):
        # Base
        args = config.config(["--project-path", "/datasets"])
        
        self.assertEqual(get_submodel_args_dict(args), 
            {'orthophoto-cutline': True, 'skip-3dmodel': True, 'dem-euclidean-map': True, 'skip-report': True})


class TestStatsInBackground(unittest.TestCase):
    """MPG: compute_statistics runs in the background on a view of the OpenSfM folder (OSFMContext.start_stats)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dataset = os.path.join(self.tmp, "opensfm")
        os.makedirs(os.path.join(self.dataset, "features"))
        for name, text in (("reconstruction.json", "level frame"), ("tracks.csv", "tracks"), ("config.yaml", "a: 1\n")):
            with open(os.path.join(self.dataset, name), "w") as f:
                f.write(text)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def read(self, *parts):
        with open(os.path.join(*parts)) as f:
            return f.read()

    def test_the_view_keeps_the_level_frame_solve_after_the_renames(self):
        octx = OSFMContext(self.dataset)
        view = octx.make_stats_view()
        self.assertEqual(view, self.dataset + "_stats_view")
        self.assertTrue(os.path.islink(os.path.join(view, "tracks.csv")) and os.path.islink(os.path.join(view, "features")))
        self.assertFalse(os.path.islink(os.path.join(view, "reconstruction.json")))
        shutil.move(os.path.join(self.dataset, "reconstruction.json"), os.path.join(self.dataset, "reconstruction.topocentric.json"))
        with open(os.path.join(self.dataset, "reconstruction.json"), "w") as f:              # the map-coordinate solve
            f.write("map coordinates")
        self.assertEqual(self.read(view, "reconstruction.json"), "level frame")
        with open(os.path.join(view, "stats", "stats.json"), "w") as f:                      # written through the view
            f.write("{}")
        self.assertTrue(os.path.isfile(os.path.join(self.dataset, "stats", "stats.json")))
        octx.remove_stats_view()
        self.assertFalse(os.path.lexists(view))
        self.assertEqual(sorted(os.listdir(self.dataset)), ["config.yaml", "features", "profile.log", "reconstruction.json",
                                                            "reconstruction.topocentric.json", "reports", "stats", "tracks.csv"])

    def test_background_stats_are_waited_for(self):
        seen = []

        def run(octx, command):
            seen.append((octx.opensfm_project_path, command))
            with open(os.path.join(octx.opensfm_project_path, "stats", "stats.json"), "w") as f:
                f.write(self.read(octx.opensfm_project_path, "reconstruction.json"))
        with mock.patch.object(OSFMContext, "run", run):
            wait = OSFMContext(self.dataset).export_stats(background=True)
            wait()
        self.assertEqual(seen, [(self.dataset + "_stats_view", "compute_statistics --diagram_max_points 100000")])
        self.assertEqual(self.read(self.dataset, "stats", "stats.json"), "level frame")
        self.assertFalse(os.path.lexists(self.dataset + "_stats_view"))

    def test_a_failure_is_raised_by_the_wait(self):
        def run(octx, command):
            raise RuntimeError("compute_statistics failed")
        with mock.patch.object(OSFMContext, "run", run):
            wait = OSFMContext(self.dataset).export_stats(background=True)
            with self.assertRaises(RuntimeError):
                wait()
        self.assertFalse(os.path.lexists(self.dataset + "_stats_view"))

    def test_otherwise_they_run_at_once_as_before(self):
        seen = []
        with mock.patch.object(OSFMContext, "run", lambda octx, command: seen.append(octx.opensfm_project_path)):
            OSFMContext(self.dataset).export_stats()()
        self.assertEqual(seen, [self.dataset])
        self.assertFalse(os.path.lexists(self.dataset + "_stats_view"))

if __name__ == '__main__':
    unittest.main()