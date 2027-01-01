"""spheric2_dualsphysics_case.py - write the DualSPHysics definition file of SPHERIC benchmark test 2 (the dam break
of Kleefsman et al. 2005 with the box) from the packaged dam-break example, so that DualSPHysics and this solver
run the same tank (cases/dambreak3d_spheric2_*, utils/geometry/_demo_dambreak_case.py --geometry spheric2).

    spheric2_dualsphysics_case.py --source .../01_DamBreak/CaseDambreak_Def.xml --settings own|equal --dp 0.01
                                  --out Spheric2Own10_Def.xml [--time-max 6] [--time-out 0.01]
                                  [--alpha 0.01 | --laminar 1e-6] [--density-diffusion]

The packaged file is read from the local DualSPHysics folder and only edited: nothing of it is stored here.

  geometry    tank 3.22 x 1 x 1 m (open top), water 1.228 x 1 x 0.55 m at x = 0, box 0.161 x 0.403 x 0.161 m with
              its front face at x = 2.3955 and centred in y: the frame of our case (the published drawing mirrored).
  settings    own:   the packaged dam-break settings (dynamic boundary particles, artificial viscosity 0.1, Verlet,
                     no density diffusion, no shifting, h = sqrt(3) dp)
              equal: the settings of the earlier comparison runs (h = 2 dp, symplectic, Fourtakas density
                     diffusion, shifting of Skillen type with the free-surface threshold 2.75)
              --alpha replaces the artificial viscosity coefficient (0.1 in the packaged case) in either set.
              --laminar NU switches to the laminar viscosity treatment (ViscoTreatment LAM) with the kinematic
              viscosity NU in m^2/s: the same physical viscosity as our materials.yaml, for a comparison in which
              both codes use one viscosity.
  output      every --time-out seconds, but only the particles around the four height probes and around the
              sensors on the box (<outputparts>); every tenth output holds all particles. The domain reaches 60 %
              above the walls (1.6 m, as our grid).
"""
import argparse
import pathlib
import re

PROBES_X = (0.582, 1.732, 2.228, 2.724)      # H4, H3, H2, H1 from the back wall of the reservoir
GEOMETRY = """<mainlist>
                    <setshapemode>dp | bound</setshapemode>
                    <setdrawmode mode="full" />
                    <setmkfluid mk="0" />
                    <drawbox>
                        <boxfill>solid</boxfill>
                        <point x="0" y="0" z="0" />
                        <size x="1.228" y="1" z="0.55" />
                    </drawbox>
                    <setmkbound mk="0" />
                    <drawbox>
                        <boxfill>bottom | left | right | front | back</boxfill>
                        <point x="0" y="0" z="0" />
                        <size x="3.22" y="1" z="1" />
                    </drawbox>
                    <setmkvoid />
                    <drawbox>
                        <boxfill>solid</boxfill>
                        <point x="2.3955" y="0.2985" z="0" />
                        <size x="0.161" y="0.403" z="0.161" />
                    </drawbox>
                    <setmkbound mk="1" />
                    <drawbox>
                        <boxfill>top | left | right | front | back</boxfill>
                        <point x="2.3955" y="0.2985" z="0" />
                        <size x="0.161" y="0.403" z="0.161" />
                    </drawbox>
                </mainlist>"""


def output_filter() -> str:
    lines = ['        <special>',
             '            <outputparts preselection="none">',
             '                <ignore nparts="10" />']
    for x in PROBES_X:
        lines += ['                <filterpos operation="add">',
                  f'                    <posmin x="{x - 0.05:.4f}" y="0.44" />',
                  f'                    <posmax x="{x + 0.05:.4f}" y="0.56" />',
                  '                </filterpos>']
    lines += ['                <filterpos operation="add">',
              '                    <posmin x="2.30" y="0.40" />',
              '                    <posmax x="2.62" y="0.60" z="0.27" />',
              '                </filterpos>',
              '            </outputparts>',
              '        </special>']
    return "\n".join(lines) + "\n"


def substitute(text: str, pattern: str, replacement: str) -> str:
    result, count = re.subn(pattern, replacement, text, flags=re.DOTALL)
    if count != 1:
        raise SystemExit(f"pattern found {count} times, expected once: {pattern}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="the packaged CaseDambreak_Def.xml")
    parser.add_argument("--settings", choices=("own", "equal"), required=True)
    parser.add_argument("--dp", type=float, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--time-max", type=float, default=6.0)
    parser.add_argument("--time-out", type=float, default=0.01)
    viscosity = parser.add_mutually_exclusive_group()
    viscosity.add_argument("--alpha", type=float, default=None,
                           help="artificial viscosity coefficient (packaged: 0.1)")
    viscosity.add_argument("--laminar", type=float, default=None,
                           help="laminar viscosity treatment with this kinematic viscosity in m^2/s")
    parser.add_argument("--density-diffusion", action="store_true",
                        help="with --settings own: switch Fourtakas' density diffusion on (DensityDT FO), nothing "
                             "else changed - to see how much of the packaged settings' pressure error it removes")
    arguments = parser.parse_args()

    text = pathlib.Path(arguments.source).read_text(encoding="utf-8")
    text = substitute(text, r'<definition dp="[0-9.]+"', f'<definition dp="{arguments.dp:g}"')
    text = substitute(text, r'<pointmax x="2" y="1" z="1" />', '<pointmax x="3.5" y="1.2" z="1.2" />')
    text = substitute(text, r"<mainlist>.*</mainlist>", GEOMETRY)
    text = substitute(text, r'(key="TimeMax" value=")[0-9.]+"', rf'\g<1>{arguments.time_max:g}"')
    text = substitute(text, r'(key="TimeOut" value=")[0-9.]+"', rf'\g<1>{arguments.time_out:g}"')
    text = substitute(text, r'z="default \+ 50%"', 'z="default + 60%"')
    text = substitute(text, r"( *<parameters )", output_filter() + r"\g<1>")
    if arguments.alpha is not None:
        text = substitute(text, r'(key="Visco" value=")0.1"', rf'\g<1>{arguments.alpha:g}"')
    if arguments.laminar is not None:
        text = substitute(text, r'(key="ViscoTreatment" value=")ART"', r'\g<1>LAM"')
        text = substitute(text, r'(key="Visco" value=")0.1"', rf'\g<1>{arguments.laminar:g}"')
    if arguments.density_diffusion:
        if arguments.settings != "own":
            raise SystemExit("--density-diffusion is for --settings own (the equal settings have it)")
        text = substitute(text, r'(key="DensityDT" value=")NO"', r'\g<1>FO"')
    if arguments.settings == "equal":
        text = substitute(text, r'<coefh value="1.0"', '<coefh value="1.1547005"')
        text = substitute(text, r'(key="StepAlgorithm" value=")VER"', r'\g<1>SYM"')
        text = substitute(text, r'(key="DensityDT" value=")NO"', r'\g<1>FO"')
        text = substitute(text, r'(key="Shifting" value=")NO"', r'\g<1>SK"')
        text = substitute(text, r'(key="ShiftSkTFS" value=")0"', r'\g<1>2.75"')
    pathlib.Path(arguments.out).write_text(text, encoding="utf-8")
    print(f"[spheric2] {arguments.settings} settings, dp {arguments.dp:g} -> {arguments.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
