"""Axisymmetric, piecewise linear cavity. Authored millimetres, SI at the solver."""
from pathlib import Path
import csv, hashlib, json, math, re
import numpy as np
from scipy.interpolate import CubicSpline

EXAMPLES = Path(__file__).resolve().parent / "examples"
ORIGIN = 0.2


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


class Vessel:
    def __init__(self, spec):
        require(set(spec) == {"profile_mm", "sides", "capacity_ml", "pivot_mm", "base_mm", "height_mm"},
                "supply the cavity profile, sides, capacity_ml (or null), pivot_mm, base_mm and height_mm")
        hr = np.asarray(spec["profile_mm"], dtype=float)
        require(hr.ndim == 2 and 2 <= len(hr) <= 256 and hr.shape[1] == 2 and np.isfinite(hr).all(),
                "expected 2 to 256 finite [height, radius] pairs")
        self.h, self.r = hr.T
        h, r = self.h, self.r
        require(h[0] == 0 and (np.diff(h) > 0).all() and np.min(r) > 0, "invalid height or bore radius")
        self.sides = n = spec["sides"]
        require(type(n) is int and 12 <= n <= 256, "sides must be an integer from 12 to 256")
        self.pivot, self.base, self.height = (spec[k] for k in ("pivot_mm", "base_mm", "height_mm"))
        require(all(number(x) for x in (self.pivot, self.base, self.height)) and
                0 <= self.pivot <= h[-1] and self.base >= 0 and self.height >= h[-1]+self.base,
                "invalid pivot or outer dimensions")
        section = n * math.sin(2*math.pi/n) / 2
        nominal = float(section * np.sum(np.diff(h)*(r[:-1]**2+r[:-1]*r[1:]+r[1:]**2))/3000)
        self.ml = nominal if spec["capacity_ml"] is None else spec["capacity_ml"]
        require(number(self.ml) and self.ml > 0, "invalid capacity")
        self.scale = (self.ml/nominal)**(1/3)
        self.unit = self.scale * .001
        self.radius = float(max(r)*self.unit)
        self.reach = math.hypot(self.radius, max(self.pivot,h[-1]-self.pivot)*self.unit)

    def clearance(self, local):
        x, y, z = np.moveaxis(local/self.unit, -1, 0)
        z = z+self.pivot
        half = np.pi/self.sides
        radial = np.hypot(x,y)*np.cos(np.remainder(np.arctan2(y,x),2*half)-half)/np.cos(half)
        return self.scale*np.minimum(np.minimum(z,self.h[-1]-z), np.interp(z,self.h,self.r)-radial)

    def seeds(self, n, d):
        # Allocate the solver entity away from the wall first. Then seed complete layers from below.
        m = math.ceil(self.radius/d)
        require(m <= 128 and self.h[-1]*self.unit/d < 1024, "profile aspect ratio/resolution unsupported")
        axis = np.arange(-m+.5,m)*d
        grid = [(x,y) for x in axis for y in axis]
        grid.sort(key=lambda pt:np.hypot(*pt))
        pts = []
        for k in range(int(self.h[-1]*self.unit/d)):
            z = (.65+k)*d
            if z > self.h[-1]*self.unit-.45*d:
                break
            rad = np.interp(z/self.unit,self.h,self.r)*self.unit*np.cos(np.pi/self.sides)-.47*d
            for x, y in grid:
                if np.hypot(x,y) >= rad:
                    break
                pts.append((x,y,z-self.pivot*self.unit+ORIGIN))
                if len(pts) == n:
                    arr = np.array(pts, dtype=np.float32)
                    require(self.clearance(arr-[0,0,ORIGIN]).min() > 0, "outside at initialization")
                    return arr
        raise ValueError("too few safe seed positions, refine resolution or check fill and profile")

    def collider(self, dest, d):
        # Add thickness outward only. The closing cylinder begins exactly at the rim.
        pad = max(11., 2.1*d/self.unit)
        floor = max(12., pad)
        profile = [(0,-floor),(self.r[0]+pad*.8,-floor)] + list(zip(self.r+pad,self.h))
        profile += list(zip(self.r[::-1], self.h[::-1]))+[(0,0)]
        lines, prev, count = [], [], 0
        for r,z in profile:
            ids = []
            for j in range(self.sides if r else 1):
                t = 2*np.pi*j/self.sides
                x,y,h = np.array([r*np.cos(t),r*np.sin(t),z-self.pivot])*self.unit
                count += 1
                ids.append(count)
                lines.append(f"v {x:.9f} {y:.9f} {h:.9f}")
            if prev:
                for j in range(self.sides):
                    v,w = prev[j%len(prev)],prev[(j+1)%len(prev)]
                    a,b = ids[j%len(ids)],ids[(j+1)%len(ids)]
                    if v != w:
                        lines.append(f"f {v} {w} {a}")
                    if a != b:
                        lines.append(f"f {w} {b} {a}")
            prev = ids
        (dest/"inner_wall.obj").write_text("\n".join(lines)+"\n")
        z = (self.h[-1]-self.pivot+floor/2)*self.unit
        radius = (self.r[-1]+pad-1)*self.unit
        path = dest/"seal.urdf"
        path.write_text(f"""<robot name="v6_fluid"><link name="held">
<inertial><mass value="0.65"/><inertia ixx="0.0035" iyy="0.0035" izz="0.0007" ixy="0" iyz="0" ixz="0"/></inertial>
<collision name="wall"><geometry><mesh filename="inner_wall.obj"/></geometry></collision>
<collision name="lid"><origin xyz="0 0 {z}"/><geometry><cylinder radius="{radius}" length="{floor*self.unit}"/></geometry></collision>
</link></robot>""")
        return path.resolve()


def localize(world, motion):
    x,y,z = np.moveaxis(world,-1,0)
    c,s = np.cos(motion[:,2,None]), np.sin(motion[:,2,None])
    x = x-motion[:,0,None]
    z = z-ORIGIN-motion[:,1,None]
    return np.stack([x*c-z*s,y,x*s+z*c],axis=-1)


def motions(path):
    if path.suffix == ".npz":
        with np.load(path,allow_pickle=False) as src:
            for key in src.files:
                require(re.fullmatch("[qf][1-9][0-9]*",key), "motion NPZ must contain q<ID>, f<ID> only")
            require({k[1:] for k in src if k[0]=="q"} == {k[1:] for k in src if k[0]=="f"}, "unpaired q/f")
            for key in src:
                if key.startswith("q"):
                    fps = src["f"+key[1:]].item()
                    require(number(fps) and fps>0, "invalid FPS")
                    q = np.array(src[key],dtype=float)
                    yield int(key[1:]), np.arange(len(q))/fps, q
    else:
        require(path.suffix == ".csv", "expected .csv or .npz")
        rows = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            it = csv.reader(stream)
            require(next(it,[]) == ["clip","time_s","x_m","z_m","theta_rad"], "unexpected motion columns")
            for row in it:
                require(len(row)==5, "expected five columns")
                rows.setdefault(int(row[0]),[]).append(list(map(float,row[1:])))
        for i, values in rows.items():
            a = np.array(values)
            yield i, a[:,0], a[:,1:]


class Case:
    def __init__(self, source):
        path = Path(source)
        if str(source) in ("pet596","column"):
            path = EXAMPLES/str(source)/"case.json"
        self.path = path.resolve()
        self.config = cfg = read(path)
        require(set(cfg)=={"schema","vessel","motion","motion_scale","split","hz","settle_s","rho","sigma","variants"}
                and cfg["schema"]=="v6.fluid/1", "bad case fields/schema")
        self.vessel = Vessel(cfg["vessel"])
        self.hz = cfg["hz"]
        require(type(self.hz) is int and 1 <= self.hz <= 50000, "bad Hz")
        require(all(number(cfg[k]) for k in ["settle_s","rho","sigma"]) and
                0 < cfg["settle_s"] <= 10 and cfg["rho"]>0 and cfg["sigma"]>=0, "invalid material/settling")
        require(cfg["motion_scale"] in ("metric","profile"), "motion_scale must be metric or profile")
        path = (self.path.parent/cfg["motion"]).resolve()
        require(path.parent == self.path.parent, "keep motion beside case.json")
        self.motion_path = path
        self.split = cfg["split"]
        require(set(self.split)=={"model","fit","holdout"} and all(isinstance(xs,list) for xs in self.split.values()),
                "split must specify model / fit / holdout")
        self.ids = [i for xs in self.split.values() for i in xs]
        require(self.ids and all(type(i) is int and i>0 for i in self.ids) and
                len(set(self.ids))==len(self.ids), "empty, invalid or overlapping split")
        self.tracks = {}
        for i,t,q in motions(path):
            require(q.shape == (len(t),3) and len(t)>=2 and np.isfinite(q).all() and
                    np.isfinite(t).all() and t[0]==0 and (np.diff(t)>0).all(), f"bad track {i}")
            require(np.max(abs(q[0]))<1e-8 and np.max(abs(np.diff(q[:,2]))) < np.pi,
                    "start upright at origin and unwrap angles")
            require(t[-1]*self.hz <= 5e6, "split long recordings before solving")
            ticks = np.rint(t*self.hz).astype(int)
            require((np.diff(ticks)>0).all(), "frame timestamps collide at solver frequency")
            if cfg["motion_scale"]=="profile":
                q[:,:2] *= self.vessel.scale
            self.tracks[i] = (t,q,ticks)
        require(set(self.ids)==set(self.tracks), "motion IDs differ from split")
        self.variants = cfg["variants"]
        require(isinstance(self.variants,dict) and self.variants, "missing variants")
        for key,v in self.variants.items():
            require(re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,39}",key) and set(v)=={"fill","mu","box"},
                    "bad variant")
            require(number(v["mu"]) and v["mu"]>=0 and number(v["fill"]) and 0<v["fill"]<1, "bad viscosity/fill")
            require(len(v["box"])==3 and all(type(n) is int and n>=2 for n in v["box"])
                    and math.prod(v["box"])<=250000, "bad particle lattice")
            n,d = self.resolution(key)
            require(v["mu"]/self.hz <= .04*d*d, "Genesis viscosity time step bound exceeded, increase hz")

    def resolution(self, key):
        v = self.variants[key]
        n = math.prod(v["box"])
        return n, (self.vessel.ml*v["fill"]*1e-6/n)**(1/3)

    def sample(self, i, ticks):
        t,q,_ = self.tracks[i]
        return CubicSpline(t,q)(np.minimum(t[-1],np.asarray(ticks)/self.hz))
