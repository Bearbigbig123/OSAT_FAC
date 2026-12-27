"""Generate synthetic FAC CSV files and a matching AllChart workbook."""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

from fac_control_limits import FACControlLimitCalculator


PATTERNS = (
    "Normal", "Skew-Right", "Skew-Left", "Bimodal", "Near Normal",
    "Normal Kurt", "Attribute", "Constant", "Near Constant", "Insufficient Data",
)
HEADERS = (
    "GroupName", "ChartName", "ChartID", "Material_no", "Target", "UCL",
    "LCL", "USL", "LSL", "Characteristics", "DetectionLimit", "ExpectedPattern",
    "SampleCount", "Resolution", *(f"WE{i}" for i in range(1, 11)),
    "CU1", "CU2", "digit", "smplngrefresh",
)


def sample(pattern, rng):
    n = 600
    if pattern == "Normal":
        return rng.normal(0, 0.65, n)
    if pattern in ("Skew-Right", "Skew-Left"):
        direction = 1 if pattern == "Skew-Right" else -1
        return direction * (rng.gamma(2, 0.45, n) - 0.9)
    if pattern == "Bimodal":
        return np.r_[rng.normal(-1.2, 0.21, n // 2), rng.normal(1.2, 0.21, n // 2)]
    if pattern == "Near Normal":
        return np.round(rng.normal(0, 0.65, n), 1)
    if pattern == "Normal Kurt":
        return rng.standard_t(5, n) * 0.52
    if pattern == "Attribute":
        return rng.choice([-1, 0, 1, 2], n)
    if pattern == "Constant":
        return np.zeros(n)
    if pattern == "Near Constant":
        return np.r_[np.zeros(n - 10), np.full(10, 0.5)]
    if pattern == "Insufficient Data":
        return rng.normal(0, 0.65, rng.integers(1, 4))
    raise ValueError(f"Unknown pattern: {pattern}")


def generate(output, per_pattern, seed):
    book_path = output / "All_Chart_Information.xlsx"
    raw_dir = output / "raw_charts"
    if book_path.exists() or raw_dir.exists():
        raise FileExistsError(f"Choose an output directory without AllChart or raw_charts: {output}")

    rng = np.random.default_rng(seed)
    end = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    calculator = FACControlLimitCalculator(end_date=end)
    calculator.plot_control_chart = lambda *args, **kwargs: None
    prepared = []
    for pattern in PATTERNS:
        for slot in range(1, per_pattern + 1):
            chart_id = f"FAC_SIM_{len(prepared) + 1:03d}"
            name = f"{pattern.replace(' ', '_').replace('-', '_')}_{slot:02d}"
            info = dict(
                GroupName="FAC_SIM", ChartName=name, ChartID=chart_id,
                Material_no="MAT_FAC_SIM", Target=100, UCL=108, LCL=92,
                USL=106, LSL=94, Characteristics="Nominal", ExpectedPattern=pattern,
                Resolution=0.1 if pattern in ("Near Normal", "Constant", "Near Constant") else 0.0001,
            )
            for _ in range(200):
                values = np.round(100 + rng.permutation(sample(pattern, rng)), 4)
                count = len(values)
                dates = pd.date_range(end=end, periods=count, freq="7min")
                frame = pd.DataFrame(dict(
                    GroupName="FAC_SIM", ChartName=name,
                    point_time=dates.strftime("%Y/%m/%d %H:%M"), point_val=values,
                    Batch_ID=[f"{chart_id}_{i:04d}" for i in range(count)],
                ))
                with contextlib.redirect_stdout(io.StringIO()):
                    result = calculator.process_single_chart_data(pd.Series(info), frame)
                if result.get("Pattern") == pattern:
                    info["SampleCount"] = count
                    prepared.append((info, frame))
                    break
            else:
                raise RuntimeError(f"Could not generate {name} with seed {seed}")

    raw_dir.mkdir(parents=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Chart"
    sheet.append(HEADERS)
    for info, frame in prepared:
        frame.to_csv(raw_dir / f"FAC_SIM_{info['ChartName']}.csv", index=False)
        sheet.append([info.get(header) for header in HEADERS])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    workbook.save(book_path)
    return len(prepared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("input"))
    parser.add_argument("--per-pattern", type=int, default=20)
    parser.add_argument("--seed", type=int, default=704)
    args = parser.parse_args()
    if args.per_pattern < 1:
        parser.error("--per-pattern must be positive")
    try:
        count = generate(args.output, args.per_pattern, args.seed)
    except FileExistsError as error:
        parser.error(str(error))
    print(f"Generated {count} charts in {args.output.resolve()}")


if __name__ == "__main__":
    main()
