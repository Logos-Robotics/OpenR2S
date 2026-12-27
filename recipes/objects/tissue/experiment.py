"""Standalone V6 sheet dynamics. A prescribed pinch drive needs no robot geometry."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import soft
from common import dump, tab
from paper import solve as feed
from pour import ease


def trajectory():
    t = np.arange(450)/30
    s = lambda a,b: ease((t-a)/(b-a))
    overlap = feed()
    lift = overlap[:,2]
    return np.c_[-7-121*s(9.55,11.08),
                 1-58*s(9.55,10.82)+55*(s(11.35,11.98)-s(12.02,12.71)),
                 126+65*(1-s(.43,2.47))+lift, lift, overlap[:,4], s(3.64,4.05)]


def main(folder):
    motion = trajectory()
    with tempfile.TemporaryDirectory() as build:
        os.environ["OPENR2S_BUILD"] = build
        if os.name == "nt":
            raise RuntimeError("Use Linux or WSL for the native sheet example")
        subprocess.run([os.getenv("CC","cc"), "-O3", "-shared", "-std=c11", "-fPIC",
                        str(Path(__file__).with_name("sheet.c")), "-lm", "-o", build+"/sheet.so"], check=True)
        def case(g):
            return soft.solve(sub=24, iterations=22, gravity=g, k=52000, drag=2.2,
                              air=5.1, pleats=1.05, trajectory=motion)
        with ThreadPoolExecutor(2) as pool:
            main, zero = pool.map(case, [9810., 0.])
    def sag(q):
        return q[:,0,16,2]-q[:,0,[0,-1],2].mean(axis=1)
    np.savez_compressed(folder/"sheet.npz", grid_mm=main.astype("f"), drive=motion, fps=30)
    tab(folder/"response.csv",["time_s","sag_mm","zero_g_sag_mm","second_mm"],
        np.c_[np.arange(len(main))/30, sag(main), sag(zero), motion[:,4]])
    dump(folder/"result.json", dict(nodes=soft.H*soft.W, frames=len(main), hz=720,
         final_sag_mm=sag(main)[-1], zero_g_sag_mm=sag(zero)[-1],
         next_sheet_mm=motion[-1,4], no_overlap_mm=feed(overlap=0)[-1,4]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
