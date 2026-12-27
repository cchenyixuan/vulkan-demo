"""
step_flowchart.py OUTPUT_PREFIX - draft of the figure asked for by reviewer 1, point 2: one time step of a device in
a chain as a flow chart, with the place where each technique of the paper acts and its measured size.

Every number in the figure is one the submitted manuscript already states (tables 2 and 10, sections 3.5, 4.3 and
5.5); nothing is measured here. The chart is schematic: the box widths are not to scale, the measured durations of
the three phases are drawn to scale in the bar under it (64M square on eight devices, table 10).
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, MUTED, RULE = "#0b0b0b", "#52514e", "#b9b8b2"
PHASE = {"A": ("#dbe9fb", "#1c5cab"), "B": ("#d9f2e8", "#0f7a55"), "C": ("#fde3d6", "#b3441a")}   # fill, edge
TRANSPORT = ("#eeeeea", "#52514e")
LEFT = 13.0                                                  # x where the lanes start


def box(axis, x, y, width, height, text, fill, edge, size=6.7):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.0,rounding_size=0.08",
                                  facecolor=fill, edgecolor=edge, linewidth=0.9))
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=size, color=INK,
              linespacing=1.15)


def arrow(axis, start, end, dashed=False):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, linewidth=0.9, color=MUTED,
                                   linestyle=(0, (3, 2)) if dashed else "-"))


def span(axis, x0, x1, y, colour):
    axis.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops={"arrowstyle": "<->", "color": colour, "linewidth": 0.7})


def badge(axis, x, y, number):
    axis.text(x, y, str(number), ha="center", va="center", fontsize=6.8, color="white", weight="bold",
              bbox={"boxstyle": "circle,pad=0.18", "facecolor": INK, "edgecolor": "none"})


def main() -> int:
    prefix = sys.argv[1]
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "savefig.dpi": 240})
    figure = plt.figure(figsize=(7.4, 5.5))
    axis = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axis.set_xlim(0, 100.5)
    axis.set_ylim(-4.5, 70)
    axis.axis("off")

    # ---- lanes
    compute, transfer, host = 55.0, 44.5, 37.0
    for label, y in (("compute queue\nof device $k$", compute), ("transfer queue\nof device $k$", transfer),
                     ("host threads,\none per link", host)):
        axis.text(1.0, y + 2.6, label, ha="left", va="center", fontsize=7.2, color=MUTED, linespacing=1.15)
    for y in (transfer + 6.6, host + 6.4):
        axis.plot((LEFT - 0.5, 99.6), (y, y), color=RULE, linewidth=0.5, linestyle=(0, (1, 2)))
    axis.annotate("", xy=(99.6, 66.5), xytext=(LEFT, 66.5), arrowprops={"arrowstyle": "-|>", "color": MUTED, "linewidth": 0.8})
    axis.text(56, 68.2, "one time step (not to scale)", ha="center", va="center", fontsize=7.2, color=MUTED)

    # ---- compute queue: the three phases
    height = 5.2
    phase_a = (("predict", 13.0, 6.6), ("update_voxel", 20.2, 10.2), ("ghost_send", 31.0, 8.8))
    phase_b = (("correction_density\ninterior", 42.0, 13.8), ("force\ninterior", 56.4, 10.6))
    phase_c = (("install", 69.2, 5.8), ("correction_density\nbands", 75.6, 13.0), ("copy", 89.2, 4.2),
               ("force\nbands", 94.0, 5.6))
    for name, boxes in (("A", phase_a), ("B", phase_b), ("C", phase_c)):
        fill, edge = PHASE[name]
        for text, x, width in boxes:
            box(axis, x, compute, width, height, text, fill, edge)
        left, right = boxes[0][1], boxes[-1][1] + boxes[-1][2]
        top = compute + height
        axis.plot((left, left, right, right), (top + 1.0, top + 2.0, top + 2.0, top + 1.0), color=edge, linewidth=0.9)
        axis.text((left + right) / 2, top + 3.4, f"phase {name}", ha="center", va="center", fontsize=7.8, color=edge,
                  weight="bold")
    arrow(axis, (39.8, compute + height / 2), (42.0, compute + height / 2))
    arrow(axis, (67.0, compute + height / 2), (69.2, compute + height / 2))

    # ---- transport of the outgoing and of the incoming packets
    fill, edge = TRANSPORT
    box(axis, 40.5, transfer, 9.0, 4.4, "readback", fill, edge)
    box(axis, 49.5, host, 10.5, 4.4, "host copy", fill, edge)
    box(axis, 60.0, transfer, 8.0, 4.4, "upload", fill, edge)
    arrow(axis, (35.4, compute), (42.5, transfer + 4.4))                      # ghost_send -> readback
    arrow(axis, (45.0, transfer), (51.0, host + 4.4), dashed=True)            # to the threads of the outgoing links
    arrow(axis, (58.5, host + 4.4), (64.0, transfer), dashed=True)            # from the threads of the incoming links
    arrow(axis, (66.0, transfer + 4.4), (71.0, compute))                      # upload -> install
    axis.text(48.0, host + 2.2, "packets to\ndevices $k \\pm 1$", ha="right", va="center", fontsize=6.6, color=MUTED,
              linespacing=1.1)
    axis.text(61.5, host + 2.2, "packets from\ndevices $k \\pm 1$", ha="left", va="center", fontsize=6.6, color=MUTED,
              linespacing=1.1)
    span(axis, 40.5, 68.0, host - 1.6, INK)
    axis.text(54.25, host - 3.0, "transport time $t_\\mathrm{tr}$ of a link", ha="center", va="center", fontsize=6.8,
              color=INK)
    span(axis, 42.0, 67.0, compute - 1.3, PHASE["B"][1])
    axis.text(54.5, compute - 2.7, "$T_B$", ha="center", va="center", fontsize=7.4, color=PHASE["B"][1])

    # ---- the badges on the chart
    top = compute + height + 0.1
    for number, (x, y) in {1: (25.3, top), 2: (35.4, top), 3: (56.1, top), 4: (54.75, host + 4.5), 5: (82.1, top),
                           6: (14.2, 64.0)}.items():
        badge(axis, x, y, number)

    # ---- measured durations (table 10 of the manuscript), to scale
    axis.text(LEFT, 29.5, "64M square on eight devices (table 10), median per step, to scale:", ha="left", va="center",
              fontsize=7.2, color=INK)
    bar_y, scale, start = 25.8, 86.4 / 10.70, LEFT
    for name, duration in (("A", 0.86), ("B", 9.18), ("C", 0.62)):
        fill, edge = PHASE[name]
        width = duration * scale
        axis.add_patch(FancyBboxPatch((start, bar_y), width - 0.25, 2.0, boxstyle="square,pad=0", facecolor=fill,
                                      edgecolor=edge, linewidth=0.8))
        last = name == "C"                                   # the narrow last bar: its label ends at the bar's end
        axis.text(start + (width - 0.25 if last else width / 2), bar_y - 1.4, f"{name}: {duration:.2f} ms",
                  ha="right" if last else "center", va="center", fontsize=6.9, color=edge)
        start += width
    axis.text(LEFT, 21.4, "step 10.70 ms against 10.22 ms for the ideal chain ($\\eta = 0.956$); the difference is "
              "phase C, 0.62 ms instead of 0.09 ms.", ha="left", va="center", fontsize=7.0, color=MUTED)

    # ---- where each technique acts and how much
    notes = (
        (1, "Persistent voxel lists on an extended index space (update_voxel): no sort, ghost columns addressed like own\n"
            "ones. Cost: 3.3 % of the step in 2-D, 0.5 % in 3-D (table 2)."),
        (2, "One halo packet per step (ghost_send, install): two replica columns, migrants and departed copies travel\n"
            "together, 32 B per replica. Packing and installing take 14 µs (16M, 2-D) to 24 µs (8M, 3-D) per step."),
        (3, "Interior variants of the two sweeps (bands of 2 and 3 columns left out) read no neighbour data: phase B is\n"
            "the window $T_B$ that hides the transport, 86 % of the step above."),
        (4, "Host-staged transport on its own queue (readback, host copy, upload) runs during phase B and delays phase C\n"
            "by max(0, $t_\\mathrm{tr} - T_B$): zero from 2M particles per device up, 1.8–2.0 ms per step at 1M and below."),
        (5, "Seam work, the only redundant computation: the receiver recomputes the first ghost column and phase C\n"
            "sweeps the bands. About 4 % of the step above (1 % of the particles), 25 % in a cube with 4–5 columns."),
        (6, "Two steps in flight: step $n + 1$ is submitted before step $n$ completes, which hides the host round trip\n"
            "(3.9 % of the throughput at 1M particles, 0.6 % at 32M, one device)."),
    )
    note_y = 17.6
    for number, text in notes:
        badge(axis, 14.0, note_y - 0.9, number)
        axis.text(16.2, note_y, text, ha="left", va="top", fontsize=6.9, color=INK, linespacing=1.2)
        note_y -= 3.45
    for extension in ("pdf", "png"):
        figure.savefig(f"{prefix}.{extension}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
