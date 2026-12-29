#!/usr/bin/env python3
"""Build an OpenMC HDF5 library from raw ENDF/B-VI.8 files (needs openmc + NJOY2016).

1. curl -O https://www.nndc.bnl.gov/endf-b6.8/endfb6.tar.gz
   sha256 291aa78f0aa267d82b9650ac2bc7dde6cc1b36e284ffff890365fda1d1204edf
2. mkdir tapes && tar xzf endfb6.tar.gz -C tapes
3. python -I build_endfb68.py --tapes tapes --out endfb-vi.8-hdf5
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import openmc.data
from openmc.data import njoy

# (Z, A) -> every nuclide in the VVER-440 model, plus the steel reflector set.
MODEL = [(1, 1), (1, 2), (5, 10), (5, 11), (6, 0), (8, 16), (8, 17),
         (26, 54), (26, 56), (26, 57), (26, 58),
         (40, 90), (40, 91), (40, 92), (40, 94), (40, 96), (41, 93),
         (64, 154), (64, 155), (64, 156), (64, 157), (64, 158),
         (92, 234), (92, 235), (92, 238)]
STEEL = [(24, 50), (24, 52), (24, 53), (24, 54),
         (28, 58), (28, 60), (28, 61), (28, 62), (28, 64), (25, 55),
         (14, 28), (14, 29), (14, 30), (22, 0), (15, 31)]
HF = [(72, a) for a in (174, 176, 177, 178, 179, 180)]            # cladding impurity
TEMPS = [293.6, 500.0, 543.15, 600.0, 900.0, 1200.0]   # K; 543.15 K = benchmark
MAT_H_IN_H2O = 1


def split_tapes(tapes, dest):
    """Write the latest revision of each NSUB=10 (neutron) and NSUB=12 (thermal)
    material to its own ENDF file. Tapes are cumulative: the highest tape number
    holds the latest revision. NLIB != 0 (ENDF/HE-VI high-energy) is skipped."""
    latest = {}
    for tape in sorted(Path(tapes).glob('tape.*'), key=lambda p: int(p.suffix[1:])):
        lines, mat = [], None
        with open(tape, errors='replace') as f:
            f.readline()                                 # tape label
            for line in f:
                m = int(line[66:70])
                if m == -1:
                    break
                lines.append(line)
                if m == 0 and line[70:72] == ' 0':       # MEND
                    nlib, nsub = int(lines[0][44:55]), int(lines[2][44:55])
                    mat = int(lines[0][66:70])
                    if nlib == 0 and nsub in (10, 12):
                        latest[nsub, mat] = (tape.name, lines)
                    lines = []
    out = {}
    for (nsub, mat), (tape, lines) in latest.items():
        p = Path(dest) / f'{"n" if nsub == 10 else "tsl"}_{mat:04d}.endf'
        with open(p, 'w') as f:
            f.write(f'{"ENDF/B-VI.8 " + tape:<66}   1 0  0    0\n')
            f.writelines(lines)
            f.write(f'{"":<66}  -1 0  0    0\n')
        za = round(float(lines[0][:11].replace('+', 'e+').replace('ee', 'e')))
        out[nsub, mat] = p, (za // 1000, za % 1000), lines[4][33:44].strip(), tape
    return out


# NJOY's ACER loops forever on the photon angular data (MF14) of these files.
# Detailed photon production is switched off; neutron data are unaffected.
NO_PHOTON_DETAIL = {'n_1425.endf'}                      # Si28


def neutron(path, out):
    tpl = '\n1 1 {ismooth}/'
    if path.name in NO_PHOTON_DETAIL:
        assert tpl in njoy._TEMPLATE_ACER
        njoy._TEMPLATE_ACER = njoy._TEMPLATE_ACER.replace(tpl, '\n1 0 {ismooth}/')
    d = openmc.data.IncidentNeutron.from_njoy(path, temperatures=TEMPS)
    h5 = Path(out) / f'{d.name}.h5'
    d.export_to_hdf5(h5, 'w', libver='earliest')
    njoy._TEMPLATE_ACER = njoy._TEMPLATE_ACER.replace('\n1 0 {ismooth}/', tpl)
    return d.name, d.temperatures


def thermal(h1, tsl, out):
    d = openmc.data.ThermalScattering.from_njoy(h1, tsl)
    d.name = 'c_H_in_H2O'
    d.export_to_hdf5(Path(out) / 'c_H_in_H2O.h5', 'w', libver='earliest')
    return d.name, d.temperatures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tapes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    endf = out / 'endf'
    endf.mkdir(exist_ok=True)
    mats = split_tapes(a.tapes, endf)
    # LIS0 (isomers) are excluded by keeping the first MAT seen per (Z, A)
    found = {}
    for (nsub, mat), (p, za, _, tape) in sorted(mats.items()):
        if nsub == 10:
            found.setdefault(za, (p, tape))
    missing = [za for za in MODEL if za not in found]
    if missing:
        raise SystemExit(f'Missing from ENDF/B-VI.8 (Z, A): {missing}')
    print('Steel nuclides not available:', [za for za in STEEL if za not in found])
    tsl = mats[12, MAT_H_IN_H2O][0]
    todo = [za for za in MODEL + HF + STEEL if za in found]
    for za in todo:
        print('source', za, found[za][0].name, found[za][1])
    failed = []
    with ProcessPoolExecutor(a.jobs) as ex:
        jobs = {ex.submit(neutron, found[za][0], out): za for za in todo}
        jobs[ex.submit(thermal, found[1, 1][0], tsl, out)] = 'H in H2O'
        for j in as_completed(jobs):
            try:
                print('ok', *j.result(), flush=True)
            except Exception as e:
                failed.append(jobs[j])
                print('FAILED', jobs[j], repr(e)[:500], flush=True)
    lib = openmc.data.DataLibrary()
    for h5 in sorted(out.glob('*.h5')):
        lib.register_file(h5)
    lib.export_to_xml(out / 'cross_sections.xml')
    if failed:
        raise SystemExit(f'Failed: {failed}')


if __name__ == '__main__':
    main()
