"""Refine the three survey cells with discordant contact outcomes in the replay."""
import csv
import sys
from pathlib import Path
import numpy as np
from motion import load, particles, initial, center, drive, evolve


def refine():
    g = load()
    p = particles(8)
    x = initial(8,center(g,p,260))
    x[0,0] += .04
    for f,a in [(65.,3375.),(70.,3750.),(70.,3875.)]:
        for steps in (64,128,256,512):
            y,s = evolve(g,p,x,drive(120,a,f,260.),f,steps,1,samples=4)
            strobes = y[-160:][3::4,:,:3]
            label = {1:'exit',2:'contact'}.get(int(s[0]),'unresolved')
            if not s[0]:
                for k in (1,2,4):
                    if np.sqrt(np.mean((strobes[k:]-strobes[:-k])**2)) < 1e-4:
                        label = 'T' if k==1 else f'{k}T'
                        break
            yield [f,a,steps,label,s[1],s[2]]


if __name__ == '__main__':
    with Path(sys.argv[1]).open('x',newline='') as stream:
        w = csv.writer(stream)
        w.writerow('Hz peak_V steps regime periods min_mm'.split())
        w.writerows(refine())
