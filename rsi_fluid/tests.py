"""NumPy/SciPy tests. No original footage, GPU or model endpoint."""
import hashlib, tempfile, unittest, shutil
from pathlib import Path
import numpy as np
from .model import Case, EXAMPLES, ORIGIN, read, write, sha, localize, canonical
from .pipeline import describe, gauge, inspect_clip, labels_for, verify_run, provenance, run


class Checks(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tmp = Path(work.name)
        self.cfg = read(EXAMPLES/"column"/"case.json")
        self.motion = self.tmp/"motion.csv"
        shutil.copyfile(EXAMPLES/"column"/"motion.csv",self.motion)

    def custom(self):
        p = self.tmp/"case.json"
        write(p,self.cfg)
        return Case(p)

    def test_water_volume_and_seed_clearance(self):
        c = Case("pet596")
        info = describe(c,"fit",c.ids)
        self.assertAlmostEqual(info["water_ml"],193.7)
        self.assertEqual(info["particles"],1560)
        self.assertEqual(info["frames"],2470)
        n,d = c.resolution("fit")
        self.assertAlmostEqual(n*d**3*1e6,193.7)
        self.assertGreater(c.vessel.clearance(c.vessel.seeds(n,d)-[0,0,ORIGIN]).min(),0)

    def test_inverse_rotation(self):
        q = np.array([[.12,.01,np.pi/2]])
        world = np.array([[[.15,0,.19]]])
        np.testing.assert_allclose(localize(world,q),[[[.02,0,.03]]],atol=1e-12)

    def test_ambiguous_split(self):
        self.cfg["split"]["holdout"] = [1]
        with self.assertRaises(ValueError):
            self.custom()

    def test_negative_mu(self):
        self.cfg["variants"]["water"]["mu"] = -1
        with self.assertRaises(ValueError):
            self.custom()

    def test_bad_profile(self):
        self.cfg["vessel"]["profile_mm"].append([68,8])
        with self.assertRaises(ValueError):
            self.custom()

    def test_uneven_clock_and_metric_motion(self):
        self.cfg["vessel"]["capacity_ml"] = 220
        self.motion.write_text(self.motion.read_text().replace("1,0.05,","1,0.0475,"))
        c = self.custom()
        self.assertEqual(c.tracks[1][2].tolist(),[0,38,80,120,160])
        self.assertAlmostEqual(c.sample(1,[160])[0,0],.002)

    def test_duplicate_time(self):
        self.motion.write_text(self.motion.read_text().replace("1,0.05,","1,0.0001,"))
        with self.assertRaises(ValueError):
            self.custom()

    def test_no_future_liquid_fields(self):
        self.motion.write_text(self.motion.read_text().replace("theta_rad","theta_rad,liquid_y"))
        with self.assertRaises(ValueError):
            self.custom()

    def test_no_hidden_labels(self):
        p = self.tmp/"labels.json"
        write(p,dict(labels={"1":[[0,"y",0,21,1]],"2":[[0,"y",0,21,1]]}))
        with self.assertRaises(ValueError):
            labels_for(Case("column"),p)

    def test_missing_band(self):
        with self.assertRaisesRegex(ValueError,"needs_evidence"):
            gauge(Case("column"), np.zeros((1,10,3)), [[0,"y",100,24,1.]])

    def test_corruption_and_stale_reuse(self):
        case = self.custom()
        path = self.tmp/"run"
        path.mkdir()
        key,ids = "water",[1]
        meta = provenance(case,key,ids,"cpu","1.6.0")
        n,d = case.resolution(key)
        v = case.vessel
        v.collider(path,d)
        t,_,ticks = case.tracks[1]
        motion = case.sample(1,ticks)
        seed = v.seeds(n,d)-[0,0,ORIGIN]
        x,y,z = seed.T
        a = motion[:,2,None]
        world = np.stack([np.cos(a)*x+np.sin(a)*z+motion[:,0,None],np.broadcast_to(y,(len(t),n)),
                         -np.sin(a)*x+np.cos(a)*z+ORIGIN+motion[:,1,None]],axis=2)
        def save():
            np.savez(path/"clip1.npz",ticks=ticks,motion=motion,world=world,rho=998.,mu=.0008,
                     S=v.scale,d=d,sigma=.072,dt=1/case.hz)
        save()
        out = inspect_clip(case,key,1,path/"clip1.npz")[1]
        write(path/"inputs.json",meta)
        write(path/"receipt.json",dict(state="executed",inputs=meta,
            key=hashlib.sha256(canonical(meta)).hexdigest(),plan=describe(case,key,ids),
            geometry={s:sha(path/s) for s in ["inner_wall.obj","seal.urdf"]},outputs={"1":out}))
        verify_run(case,path)
        self.motion.write_text(self.motion.read_text()+"\n")
        with self.assertRaises(ValueError):
            run(Case(case.path),key,ids,path,"cpu")
        shutil.copyfile(EXAMPLES/"column"/"motion.csv",self.motion)
        world[0,0,1] = 2.
        save()
        with self.assertRaisesRegex(ValueError,"outside"):
            verify_run(case,path)
        world[0,0,1] = np.nan
        save()
        with self.assertRaisesRegex(ValueError,"finite"):
            inspect_clip(case,key,1,path/"clip1.npz")

    def test_incomplete_directory(self):
        with self.assertRaises(FileNotFoundError):
            run(self.custom(),"water",[1],self.tmp,"cpu")

if __name__=="__main__":
    unittest.main()
