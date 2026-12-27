"""dualsphysics_cavity_case.py N [--sound C] [--tmax T] [--tout DT] [--boundary mDBC|DBC] [--hdp R] [--name NAME]
2-D lid-driven cavity (unit square, lid speed 1, Re = 1000) for DualSPHysics v6.0, written as <NAME>_Def.xml.

Geometry in the x-z plane (y = 0), particles at the cell centres (i + 1/2) dp, dp = 1 / N, as in our cases:
    fluid   N x N cells of the unit square
    walls   4 layers below z = 0, left of x = 0 and right of x = 1 (fixed)
    lid     4 layers above z = 1 over the whole periodic length, moving with u = (1, 0, 0)
The domain is periodic in x; DualSPHysics sets the period to the particles' extent + dp = (N + 8) dp, so the lid
re-enters on the other side with its lattice unbroken; the fixed side walls close the cavity, the lid's part above them touches no fluid.

Settings: laminar viscosity nu = 1e-3 (Re 1000), no gravity; every numerical default is the one of the package's own
laminar no-slip example with mDBC walls and no free surface (examples/mdbc/05_FlowCylinder, the NS case, flow speed
1): Symplectic, Wendland C2 with h = 2 dp (kernel radius 4 dp), CFL 0.2, speed of sound 15, no density diffusion,
Skillen shifting with coefficient -20 and no free-surface threshold, mDBC no-slip (here: normals to the four
planes). Options change one at a time: --sound (our cavity runs use 100), --density-diffusion FO, --shift-coefficient,
--hdp, --cfl, --boundary DBC, --shifting NO | SK | ADV (with --shift-adv-coefficient, --shift-adv-ale,
--shift-adv-ncpress). The package's newest laminar no-slip example without free surface (examples/vresolution/
02_FlowCylinderRe, Re 200) is --sound 20 --density-diffusion FO --shifting ADV --shift-adv-coefficient -0.8."""
import argparse
import pathlib

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("cells", type=int)
parser.add_argument("--sound", type=float, default=15.0)
parser.add_argument("--density-diffusion", choices=("NO", "FO"), default="NO")
parser.add_argument("--shift-coefficient", type=float, default=-20.0)
parser.add_argument("--shifting", choices=("NO", "SK", "ADV"), default="SK")
parser.add_argument("--shift-adv-coefficient", type=float, default=-0.8)
parser.add_argument("--shift-adv-ale", choices=("Y", "N"), default="N")
parser.add_argument("--shift-adv-ncpress", choices=("Y", "N"), default="N")
parser.add_argument("--cfl", type=float, default=0.2)
parser.add_argument("--tmax", type=float, default=100.08)
parser.add_argument("--tout", type=float, default=0.18)
parser.add_argument("--boundary", choices=("mDBC", "DBC"), default="mDBC")
parser.add_argument("--hdp", type=float, default=2.0)
parser.add_argument("--name", default=None)
arguments = parser.parse_args()

cells = arguments.cells
dp = 1.0 / cells
layers = 4
name = arguments.name or f"Cavity{cells}"


def number(value: float) -> str:
    return f"{value:.10g}"


first = 0.5 * dp                                     # first cell centre of the fluid
wall_first = (0.5 - layers) * dp                     # first cell centre of a wall on the low side
wall_span = (layers - 1) * dp
full_span = (cells + 2 * layers - 1) * dp
margin = 0.25 * dp                                   # every box reaches a quarter spacing beyond its outermost particles
normals = ""
if arguments.boundary == "mDBC":
    planes = ((0, (0, 0, 1)), (1, (1, 0, 0)), (2, (-1, 0, 0)), (3, (0, 0, -1)))
    normals = "        <normals active=\"true\">\n" + "".join(
        f"            <norplane mkbound=\"{mk}\">\n                <point auto=\"true\" />\n"
        f"                <normal x=\"{normal[0]}\" y=\"{normal[1]}\" z=\"{normal[2]}\" />\n"
        f"                <maxdisth v=\"2.0\" />\n            </norplane>\n" for mk, normal in planes) + "        </normals>\n"

text = f"""<?xml version="1.0" encoding="UTF-8" ?>
<!-- 2-D lid-driven cavity, Re = 1000, {cells} x {cells} fluid cells; written by make_cavity_case.py -->
<case>
    <casedef>
        <constantsdef>
            <gravity x="0" y="0" z="0" />
            <rhop0 value="1000" />
            <rhopgradient value="1" />
            <hswl value="0" auto="false" />
            <gamma value="7" />
            <speedsystem value="1.0" auto="false" />
            <coefsound value="{number(arguments.sound)}" />
            <speedsound value="0" auto="true" />
            <hdp value="{number(arguments.hdp)}" />
            <cflnumber value="{number(arguments.cfl)}" />
        </constantsdef>
        <mkconfig boundcount="240" fluidcount="9" />
        <geometry>
            <definition dp="{number(dp)}">
                <pointmin x="{number(wall_first)}" y="0" z="{number(wall_first)}" />
                <pointmax x="{number(1 + (layers + 1) * dp)}" y="0" z="{number(1 + (layers + 1) * dp)}" />
            </definition>
            <commands>
                <mainlist>
                    <setshapemode>real | bound</setshapemode>
                    <setdrawmode mode="full" />
                    <setmkfluid mk="0" />
                    <drawbox>
                        <boxfill>solid</boxfill>
                        <point x="{number(first - margin)}" y="0" z="{number(first - margin)}" />
                        <size x="{number((cells - 1) * dp + 2 * margin)}" y="0" z="{number((cells - 1) * dp + 2 * margin)}" />
                    </drawbox>
                    <setmkbound mk="0" />
                    <drawbox>
                        <boxfill>solid</boxfill>
                        <point x="{number(wall_first - margin)}" y="0" z="{number(wall_first - margin)}" />
                        <size x="{number(full_span + 2 * margin)}" y="0" z="{number(wall_span + 2 * margin)}" />
                    </drawbox>
                    <setmkbound mk="1" />
                    <drawbox>
                        <boxfill>solid</boxfill>
                        <point x="{number(wall_first - margin)}" y="0" z="{number(first - margin)}" />
                        <size x="{number(wall_span + 2 * margin)}" y="0" z="{number((cells - 1) * dp + 2 * margin)}" />
                    </drawbox>
                    <setmkbound mk="2" />
                    <drawbox>
                        <boxfill>solid</boxfill>
                        <point x="{number(1 + first - margin)}" y="0" z="{number(first - margin)}" />
                        <size x="{number(wall_span + 2 * margin)}" y="0" z="{number((cells - 1) * dp + 2 * margin)}" />
                    </drawbox>
                    <setmkbound mk="3" />
                    <drawbox>
                        <boxfill>solid</boxfill>
                        <point x="{number(wall_first - margin)}" y="0" z="{number(1 + first - margin)}" />
                        <size x="{number(full_span + 2 * margin)}" y="0" z="{number(wall_span + 2 * margin)}" />
                    </drawbox>
                    <shapeout file="" />
                </mainlist>
            </commands>
        </geometry>
        <motion>
            <objreal ref="3">
                <begin mov="1" start="0" finish="100000" />
                <mvrect id="1" duration="100000">
                    <vel x="1" y="0" z="0" />
                </mvrect>
            </objreal>
        </motion>
{normals}    </casedef>
    <execution>
        <parameters>
            <parameter key="SavePosDouble" value="N" />
            <parameter key="Boundary" value="{arguments.boundary}" />
            <parameter key="SlipMode" value="NS" />
            <parameter key="NoPenetration" value="N" />
            <parameter key="StepAlgorithm" value="SYM" />
            <parameter key="Kernel" value="WC2" />
            <parameter key="ViscoTreatment" value="LAM" />
            <parameter key="Visco" value="0.001" />
            <parameter key="ViscoBoundFactor" value="1" />
            <parameter key="Turbulence" value="NO" />
            <parameter key="DensityDT" value="{arguments.density_diffusion}" />
            <parameter key="DensityDTvalue" value="0.1" />
            <parameter key="Shifting" value="{arguments.shifting}" />
            <parameter key="ShiftSkCoef" value="{number(arguments.shift_coefficient)}" />
            <parameter key="ShiftSkTFS" value="0" />
            <parameter key="ShiftAdvCoef" value="{number(arguments.shift_adv_coefficient)}" />
            <parameter key="ShiftAdvALE" value="{arguments.shift_adv_ale}" />
            <parameter key="ShiftAdvNCPress" value="{arguments.shift_adv_ncpress}" />
            <parameter key="RigidAlgorithm" value="SPH" />
            <parameter key="CoefDtMin" value="0.05" />
            <parameter key="DtIni" value="0" />
            <parameter key="DtMin" value="0" />
            <parameter key="DtAllParticles" value="N" />
            <parameter key="TimeMax" value="{number(arguments.tmax)}" />
            <parameter key="TimeOut" value="{number(arguments.tout)}" />
            <parameter key="RhopOutMin" value="700" />
            <parameter key="RhopOutMax" value="1300" />
            <parameter key="XPeriodicIncZ" value="0.0" active="true" />
            <simulationdomain>
                <posmin x="default" y="default" z="default" />
                <posmax x="default" y="default" z="default" />
            </simulationdomain>
        </parameters>
    </execution>
</case>
"""
path = pathlib.Path(__file__).resolve().parent / f"{name}_Def.xml"
path.write_text(text, encoding="utf-8")
expected = (cells * cells, 2 * layers * cells + layers * (cells + 2 * layers), layers * (cells + 2 * layers))
print(f"{path.name}: dp {dp:g}, expected fluid / fixed / moving = {expected[0]:,} / {expected[1]:,} / {expected[2]:,}, speed of sound {arguments.sound:g}, {arguments.boundary}, "
      f"density diffusion {arguments.density_diffusion}, shifting {arguments.shifting} "
      f"(SK {arguments.shift_coefficient:g}; ADV {arguments.shift_adv_coefficient:g}, ALE {arguments.shift_adv_ale}), h / dp {arguments.hdp:g}")
