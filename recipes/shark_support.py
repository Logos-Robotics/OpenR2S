"""Gravity settling of the shark on a hard plane and a compliant foundation, SI."""
import argparse
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from softlab.engine import init, scene
from softlab.mesh import read_volume
from softlab.volume_guard import free_momentum
from continuum.engine import project
from ego2sim.io import write, digest

NAMES = ("board", "bed")


def support(pos, vel, faces, mass, hz, mu, bed_z, stiffness, dashpot):
    """Unilateral normal impulse, projected face quadrature and Coulomb slip."""
    import torch
    up = vel.new_tensor([0., 0., 1.])
    hard, hard_j = project(vel, up, pos[..., 2:]*hz, mu)
    a, b, c = pos[:, faces].unbind(2)
    area = (-torch.linalg.cross(b-a, c-a)[..., 2:]/6).clamp_min(0)
    weights = torch.zeros_like(pos[..., 2:])
    weights.index_add_(1, faces.flatten(), area.repeat_interleave(3, dim=1))
    k, d = stiffness*weights, dashpot*weights
    # Backward Euler for each lumped normal spring. Zero tension on release.
    gap = pos[..., 2:]-bed_z
    vz = vel[..., 2:]
    j = (-k*gap-(d+k/hz)*vz)/(mass*hz+d+k/hz)
    j = torch.where(gap+vz/hz < 0, j.clamp_min(0), 0.)
    j = torch.maximum(j, hard_j)
    tang = vel - vz*up
    slip = (mu*j/torch.linalg.vector_norm(tang, dim=-1, keepdim=True).clamp_min(1.e-8)).clamp_max(1.)
    impulse = j*up-slip*tang
    return (torch.where(bed_z > 0, impulse, hard),
            torch.where(bed_z > 0, j, hard_j))


def volume_contact(pos, vel, hz, el, ref, mass, floor=.42, iterations=4):
    """Relax each active tetrahedron symmetrically, tracking blocked floor impulses."""
    import torch
    base = pos + vel/hz
    future = base
    inv = 1/mass[0,el,:]
    reaction = torch.zeros_like(pos[...,2:])
    for i in range(iterations):
        tet = future[:,el]
        u,v,w = (tet[:,:,1:] - tet[:,:,:1]).unbind(2)
        a,b,c = torch.linalg.cross(v,w),torch.linalg.cross(w,u),torch.linalg.cross(u,v)
        diff = (floor*ref-(u*a).sum(-1)).clamp_min(0)
        active = diff > 0
        if not i:
            fired = active.sum(1)
        grad = torch.stack((-a-b-c,a,b,c),2)
        direction = grad*inv
        free = direction.clone()
        direction[...,2].masked_fill_((tet[...,2] < 2.e-6) & (direction[...,2] < 0), 0.)
        degree = torch.zeros_like(pos[...,2])
        degree.index_add_(1,el.flatten(),active.float().repeat_interleave(4,dim=1))
        # One relaxation per element keeps internal forces equal and opposite.
        relax = .9 / degree[:,el].amax(2).clamp_min(1.)
        lam = relax*diff / (grad*direction).sum((2,3)).clamp_min(1e-15)
        inc = direction*lam[...,None,None]
        blocked = (direction[...,2]-free[...,2])*lam[...,None]
        reaction.index_add_(1,el.flatten(),blocked.reshape(pos.shape[0],-1,1))
        future = future.index_add(1,el.flatten(),inc.flatten(1,2))
        reaction += (-future[...,2:]).clamp_min(0)
        future[...,2].clamp_min_(0)
    return vel+(future-base)*hz, fired, (reaction*mass).sum((1,2))*hz**2


def solve(grid, dest, hz=1920, seconds=2, roll=25., stiffness=18000., dashpot=550.):
    import torch
    if hz < 960 or hz % 120 or seconds < 1 or not 0 < stiffness or not dashpot >= 0:
        raise ValueError("Invalid clock or support")
    a, v, t, vol = read_volume(grid)
    src = np.load(grid / "volume.npz")
    rest = v.astype(float) - src["translation"]
    rot = Rotation.from_euler("x", 180+roll, degrees=True).as_matrix()
    start = (rest-[0.,0.,.075]) @ rot.T
    start[:, 2] += .0005-start[:, 2].min()
    start = np.ascontiguousarray(start, dtype=np.float32)
    dest.mkdir(parents=True, exist_ok=False)
    gs = init()
    ctx, obj, _ = scene(gs, a, start, t, vol, hz, 2)
    s = ctx.sim.fem_solver
    def gpu(value):
        return torch.as_tensor(value, dtype=torch.float32, device="cuda")
    weights = np.bincount(t.ravel(), np.repeat(vol/vol.sum()/4, 4))
    w = gpu(weights)[None, :, None]
    mass = w*a["mass_kg"]
    gravity = gpu([0.,0.,-9.81])
    el, faces = [torch.as_tensor(z, dtype=torch.long, device="cuda") for z in (t, src["boundary"])]
    ref = gpu(6*vol)
    bed_z = gpu([0.,.06])[:,None,None]
    pos = obj.get_verts_pos().clone()
    pos[...,2:] += bed_z
    s._write_data(s.fem_state.vertices.pos,pos,None,s.n_vertices,'verts_idx',None,element_shape=(3,))
    old = torch.zeros_like(pos)
    rows, nodes = [], [(pos-bed_z*gpu([0.,0.,1.])).clone()]
    for step in range(1, seconds*hz+1):
        s.substep_pre_coupling()
        pos = obj.get_verts_pos()
        field = s.fem_state.vertices.vel_next
        vel = s._read_data(field,None,None,copy=True)
        vel = free_momentum(pos,old,vel,w,gravity,hz,a["alpha_s"])
        dv, j = support(pos,vel,faces,mass,hz,a["mu_board"],bed_z,stiffness,dashpot)
        vel, fired, extra = volume_contact(pos,vel+dv,hz,el,ref,mass)
        old = vel
        s._write_data(field,vel,None,s.n_vertices,'verts_idx',None,element_shape=(3,))
        s.substep_post_coupling()
        x = obj.get_verts_pos()
        tet = x[:,el]
        u,b,c = (tet[:,:,1:]-tet[:,:,:1]).unbind(2)
        J = (torch.linalg.cross(u,b)*c).sum(-1)/ref
        rows.append(torch.stack([J.amin(1), x[...,2].amin(1), (mass*j).sum((1,2))*hz+extra,
                                 (j>0).sum((1,2)), fired, (J*ref).sum(1)/ref.sum(),extra],1))
        if step % (hz//120) == 0:
            frame = x.clone()
            frame[...,2:] -= bed_z
            nodes.append(frame)
        if step % 480 == 0:
            print(step, rows[-1].cpu().numpy(), flush=True)
    states = torch.stack(nodes).cpu().numpy()
    log = torch.stack(rows).cpu().numpy()
    if not np.isfinite(states).all() or not np.isfinite(log).all():
        raise ValueError("Nonfinite states")
    report = dict(mesh=digest(grid/"mesh.json"), hz=hz, fps=120, roll_deg=roll, profile=a,
                  foundation=dict(stiffness_N_m3=stiffness, damping_Ns_m3=dashpot, thickness_m=.06),
                  device=os.environ["R2S_DEVICE"], solver=digest(__file__),
                  columns=["min_J","base_clearance_m","normal_N","nodes","guard_count","volume_ratio","guard_floor_N"])
    for i, name in enumerate(NAMES):
        xx = states[:,i]
        steps = log[:,i]
        com = (xx*weights[None,:,None]).sum(1)
        load = steps[-hz//4:,2].mean()/(a["mass_kg"]*9.81)
        drift = np.linalg.norm(com[-30:]-com[-1],axis=-1).max()*1000
        motion = np.linalg.norm(xx[-30:]-xx[-1],axis=-1).max()*1000
        report[name] = dict(min_J=steps[:,0].min(), min_base_mm=steps[:,1].min()*1000,
            guard_floor_N=float(steps[-hz//4:,6].mean()), contact_nodes=int(steps[-1,3]), load_over_weight=load, com_drift_mm=drift,
            max_node_motion_mm=motion, min_z_mm=xx[-1,:,2].min()*1000,
            volume_ratio=steps[-1,5], com_drop_mm=(com[0,2]-com[-1,2])*1000,
            passed=bool(steps[:,0].min()>0 and steps[:,1].min()>-1e-4 and abs(load-1)<.05
                        and drift<1 and motion<3 and steps[-1,3]>0))
        np.savez_compressed(dest/(name+".npz"), nodes=xx, steps=steps, com=com)
        print(name, report[name], flush=True)
    write(dest/"summary.json", report)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("grid",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--roll",type=float,default=25.)
    parser.add_argument("--hz",type=int,default=1920)
    parser.add_argument("--seconds",type=int,default=2)
    parser.add_argument("--stiffness",type=float,default=18000.)
    parser.add_argument("--dashpot",type=float,default=550.)
    solve(**vars(parser.parse_args()))
