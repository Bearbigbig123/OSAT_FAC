"""Facility control limits. All side-indexed pairs are ordered upper, lower."""
from bisect import bisect_left, bisect_right
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from math import ulp

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, yeojohnson

from chart_limit_rules import normalized_characteristic
from CL_limit_class import CLTightenCalculator


TAIL = norm.cdf(-4) * 100
SIGN = np.array([1., -1.])
DISCRETE = {"Attribute", "Constant", "Near Constant"}
REPORT = "FAC_Control_Limit_Results.xlsx"
MAX_DIGIT = 14


def number(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return np.nan
    return value if np.isfinite(value) else np.nan


class FACControlLimitCalculator(CLTightenCalculator):
    outlier_z_threshold = 6.0
    classify_near_normal = True

    def __init__(self, *args, sampling_enabled=False, sampling_interval=15, **kwargs):
        super().__init__(*args, **kwargs)
        interval = number(sampling_interval)
        if not (1 <= interval <= 60 and interval.is_integer()):
            raise ValueError("Sampling interval must be an integer from 1 to 60 minutes")
        self.sampling_enabled = sampling_enabled
        self.sampling_interval = int(interval)

    @staticmethod
    def transform_outlier_values(values):
        spread = np.ptp(values)
        if spread == 0:
            return np.zeros_like(values, dtype=float), "Constant"
        scaled = (values - np.min(values)) / spread
        transformed, _ = yeojohnson(scaled)
        return transformed, "Min-Max + Yeo-Johnson"

    extra_output_columns = (
        "Pattern N", "Unique Count", "Unique Ratio", "Skewness", "Kurtosis", "CB",
        "digit", "Resolution Source", "Calculation Method", "ECDF UCL4", "ECDF LCL4",
        "Sampling Enabled", "Sampling Interval (min)", "Count Before Sampling", "Count After Sampling",
        "Upper K", "Lower K", "Upper OOC Before", "Lower OOC Before",
        "Upper OOC After", "Lower OOC After", "Final OOC Rate", "Adjustment History",
        "Constraint", "OOC Warning",
    )

    def pattern_diagnosis(self, values, resolution=None):
        if len(values) >= 4 and np.ptp(values) == 0:
            return "Constant", np.nan, np.nan
        pattern, sk, cb = super().pattern_diagnosis(values, resolution)
        if pattern == "Normal" and kurtosis(values, fisher=True, bias=False) >= 0.8:
            pattern = "Normal Kurt"
        return pattern, sk, cb

    def outlier_filter(self, values, pattern):
        if pattern in ("Skew-Right", "Skew-Left") and len(values) >= 4:
            values = np.asarray(values)
            median = np.median(values)
            upper, lower = self.compute_robust_sigma(values)
            threshold = self.outlier_z_threshold
            return values[(values <= median + threshold * upper)
                          & (values >= median - threshold * lower)]
        return super().outlier_filter(values, pattern)

    def estimate(self, values, pattern, resolution, active):
        center = np.median(values)
        ecdf = np.full(2, np.nan)
        discrete_bounds = None
        if pattern == "Normal":
            center = np.mean(values)
            sigma = np.full(2, np.std(values, ddof=1))
            method = "Sample Std"
        elif pattern in ("Skew-Right", "Skew-Left"):
            sigma = np.array(self.compute_robust_sigma(values))
            method = "Robust Sigma"
        elif pattern in DISCRETE:
            upper, lower = np.percentile(values, [99.73, 0.27])
            step = Decimal(str(resolution or 0))
            discrete_bounds = (Decimal(str(upper)) + step, Decimal(str(lower)) - step)
            sigma = SIGN * (np.asarray(discrete_bounds, dtype=float) - center) / 6.0
            method = "P99.73 / P0.27 ± 1 Resolution"
        elif pattern in ("Bimodal", "Near Normal", "Normal Kurt"):
            percentiles = np.array([100 - TAIL, TAIL])
            ecdf[active] = np.percentile(values, percentiles[active])
            sigma = SIGN * (ecdf - center) / 4
            method = "ECDF 4 sigma"
        else:
            raise ValueError(f"Unknown FAC pattern: {pattern}")
        sigma[~active] = np.nan
        return center, sigma, ecdf, method, discrete_bounds

    def adjust(self, raw, center, sigma, original, active, resolution, detection, digit=None, *,
               pattern=None, discrete_bounds=None):
        if resolution is None or not np.isfinite(resolution) or resolution <= 0:
            return {
                "Status": "Missing or Invalid Resolution",
                "ErrorMessage": "A positive Resolution is required to calculate suggested limits.",
            }

        if pd.isna(digit) or (isinstance(digit, str) and not digit.strip()):
            digit = None
        else:
            digit = number(digit)
            if not (0 <= digit <= MAX_DIGIT and digit.is_integer()):
                return {
                    "Status": "Invalid Digit",
                    "ErrorMessage": f"digit must be blank or an integer from 0 to {MAX_DIGIT}.",
                }
            digit = int(digit)

        step = Decimal(str(resolution))
        digits = digit + 1 if digit is not None else max(0, -step.normalize().as_tuple().exponent)
        grid = Decimal(1).scaleb(-digits)
        outward = (ROUND_CEILING, ROUND_FLOOR)
        inward = (ROUND_FLOOR, ROUND_CEILING)
        sides = np.flatnonzero(active)
        original_decimal = [Decimal(str(value)) for value in original]
        caps = original_decimal.copy()
        for side in sides:
            caps[side] = original_decimal[side].quantize(grid, rounding=inward[side])
        detection_bound = None
        if active[0] and np.isfinite(detection):
            detection_bound = Decimal(str(detection)).quantize(grid, rounding=ROUND_CEILING)
            if detection_bound > caps[0]:
                return {
                    "Status": "Conflicting Control Limits",
                    "ErrorMessage": f"DetectionLimit requires UCL ≥ {detection_bound}; original UCL allows ≤ {caps[0]}.",
                    "Constraint": "DetectionLimit, Original CL Constraint",
                }

        values = sorted(Decimal(str(value)) for value in raw)
        size = len(values)
        median = (values[(size - 1) // 2] + values[size // 2]) / 2
        median_bounds = (
            (median + step).quantize(grid, rounding=ROUND_CEILING),
            (median - step).quantize(grid, rounding=ROUND_FLOOR),
        )
        median_conflicts = []
        if active[0] and median_bounds[0] > caps[0]:
            median_conflicts.append(f"UCL ≥ {median_bounds[0]} is required, but the original UCL allows ≤ {caps[0]}.")
        if active[1] and median_bounds[1] < caps[1]:
            median_conflicts.append(f"LCL ≤ {median_bounds[1]} is required, but the original LCL allows ≥ {caps[1]}.")
        if median_conflicts:
            return {
                "Status": "Conflicting Control Limits",
                "ErrorMessage": "Median ± 1 Resolution: " + " ".join(median_conflicts),
                "Constraint": "Median ± 1 Resolution, Original CL Constraint",
            }
        constraints = set()

        def round_candidate(side, k):
            candidate = Decimal(str(center)) + (1 if side == 0 else -1) * Decimal(str(sigma[side])) * int(k)
            nearest = candidate.quantize(grid)
            # Bound inherited estimation noise before cancellation can reduce the scale.
            tolerance = Decimal(str(ulp(float(center)))) + int(k) * Decimal(str(ulp(float(sigma[side]))))
            distance = abs(candidate - nearest)
            if distance <= tolerance and distance < grid / 100:
                return nearest
            return candidate.quantize(grid, rounding=outward[side])

        def limits(k):
            pair = original_decimal.copy()
            for side in sides:
                if discrete_bounds is None:
                    pair[side] = round_candidate(side, k[side])
                else:
                    pair[side] = discrete_bounds[side].quantize(grid, rounding=outward[side])
                if (side == 0 and pair[side] > caps[side]) or (side == 1 and pair[side] < caps[side]):
                    constraints.add("Original CL Constraint")
                    pair[side] = caps[side]
            if detection_bound is not None and pair[0] < detection_bound:
                pair[0] = detection_bound
                constraints.add("DetectionLimit")
            if active.all() and pair[0] < pair[1]:
                constraints.add("No overlap - retained aligned original limits")
                return caps.copy()
            return pair

        def enforce_median_bounds(pair):
            pair = pair.copy()
            for side in sides:
                bound = median_bounds[side]
                if (side == 0 and pair[side] < bound) or (side == 1 and pair[side] > bound):
                    constraints.add("Median ± 1 Resolution")
                    pair[side] = bound
            return pair

        def counts(pair):
            return np.array([size - bisect_right(values, pair[0]) if active[0] else 0,
                             bisect_left(values, pair[1]) if active[1] else 0])

        def exceeds(count):
            return int(count) * 10000 >= size * 3

        k = np.array([6, 6])
        static = limits(k)
        current = enforce_median_bounds(static)
        ooc = counts(current)
        history = []
        while pattern not in DISCRETE and exceeds(ooc.sum()):
            eligible = []
            for side in np.flatnonzero(active & (ooc > 0)):
                if (side == 0 and current[side] >= caps[side]) or (side == 1 and current[side] <= caps[side]):
                    constraints.add("Original CL Constraint")
                elif k[side] == 10:
                    constraints.add("10 sigma")
                elif sigma[side] <= 0:
                    constraints.add("Zero sigma")
                else:
                    eligible.append(side)
            if not eligible:
                break
            side = min(eligible, key=lambda i: (-ooc[i], k[i], i))
            k[side] += 1
            current = enforce_median_bounds(limits(k))
            ooc = counts(current)
            history.append(f"{'UL'[side]}{k[side]} ({ooc.sum()})")

        original_ooc = counts(original_decimal)
        static_ooc = counts(static)
        static = np.asarray(static, dtype=float)
        current = np.asarray(current, dtype=float)
        ori_width = (SIGN * (original - center))[active].sum()
        width = (SIGN * (current - center))[active].sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            ori_k = SIGN * (original - center) / sigma
            final_k = SIGN * (current - center) / sigma
        ori_k[~np.isfinite(ori_k)] = np.nan
        final_k[~np.isfinite(final_k)] = np.nan
        return {
            "Static UCL": static[0], "Static LCL": static[1],
            "Suggest UCL": current[0], "Suggest LCL": current[1],
            "Upper K": k[0] if active[0] else np.nan, "Lower K": k[1] if active[1] else np.nan,
            "Original_UCL_K_Set": ori_k[0], "Original_LCL_K_Set": ori_k[1],
            "Suggest_UCL_K_Set": final_k[0], "Suggest_LCL_K_Set": final_k[1],
            "Ori_K_Set": ori_k[active].mean(), "Sug_K_Set": final_k[active].mean(),
            "Original_Tolerance": ori_width, "New_Tolerance": width,
            "Ori_OOC_Count": original_ooc.sum(), "Static_OOC_Count": static_ooc.sum(),
            "Upper OOC Before": static_ooc[0], "Lower OOC Before": static_ooc[1],
            "Upper OOC After": ooc[0], "Lower OOC After": ooc[1],
            "Final_OOC_Count": ooc.sum(), "Final OOC Rate": ooc.sum() / len(raw),
            "Total_Adj_Units": len(history), "Adjustment History": " -> ".join(history),
            "Constraint": ", ".join(sorted(constraints)), "OOC Warning": bool(exceeds(ooc.sum())),
        }

    def process_single_chart_data(self, chart_info_row, raw_data_df):
        result = chart_info_row.to_dict()
        original = np.array([number(result.get("UCL")), number(result.get("LCL"))])
        characteristic = normalized_characteristic(result.get("Characteristics"))
        active = np.array([characteristic != "Bigger", characteristic != "Smaller"])
        resolution = number(result.get("Resolution"))
        resolution = resolution if resolution > 0 else None
        digit = result.get("digit")
        end = pd.Timestamp(self.end_date) if self.end_date is not None else pd.Timestamp.now()
        start = pd.Timestamp(self.start_date) if self.start_date is not None else end - pd.DateOffset(years=1)
        data = raw_data_df.rename(columns={"point_time": "date", "point_val": "value"}).copy()
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data["value"] = pd.to_numeric(data["value"], errors="coerce")
        data = data.loc[data["date"].between(start, end) & np.isfinite(data["value"])]
        before_sampling = len(data)
        interval = None
        if self.sampling_enabled:
            configured = number(result.get("smplngrefresh"))
            interval = (
                int(configured) if 1 <= configured <= 60 and configured.is_integer()
                else self.sampling_interval
            )
            data = data.loc[data["date"].dt.minute.mod(interval).eq(0)]
        raw = data["value"].to_numpy()
        result.update({
            "Original UCL": original[0], "Original LCL": original[1],
            "TotalDataCount": len(raw), "Resolution_Estimated": resolution,
            "digit": digit,
            "Sampling Enabled": self.sampling_enabled,
            "Sampling Interval (min)": interval,
            "Count Before Sampling": before_sampling,
            "Count After Sampling": len(raw),
            "Resolution Source": "AllChart" if resolution else "Missing",
        })
        if len(raw) < 4:
            return dict(result, Status="Insufficient Data", Pattern="Insufficient Data", DataCountUsed=len(raw))
        if not np.isfinite(original[active]).all() or (active.all() and original[0] < original[1]):
            return dict(result, Status="Invalid Original CL")
        if resolution is None:
            return dict(result, Status="Missing or Invalid Resolution",
                        ErrorMessage="A positive Resolution is required to calculate suggested limits.",
                        **{"Suggest UCL": np.nan, "Suggest LCL": np.nan})
        sample = self.data_prep_for_pattern(raw)
        if len(sample) < 4:
            sample = raw
        pattern, sk, cb = self.pattern_diagnosis(sample, resolution)
        filtered = self.outlier_filter(raw, pattern)
        if len(filtered) < 4:
            filtered = raw
        center, sigma, ecdf, method, discrete_bounds = self.estimate(filtered, pattern, resolution, active)
        detection = number(result.get("DetectionLimit")) if characteristic == "Smaller" else np.nan
        adjustment = self.adjust(
            raw, center, sigma, original, active, resolution, detection, digit,
            pattern=pattern, discrete_bounds=discrete_bounds,
        )
        result.update(adjustment)
        if "Status" in adjustment:
            return dict(result, Pattern=pattern, DataCountUsed=len(filtered),
                        **{"Suggest UCL": np.nan, "Suggest LCL": np.nan})
        unique = len(np.unique(sample))
        tighten, diff, threshold = self.check_tighten_with_details(
            result["Original_Tolerance"], result["New_Tolerance"], len(filtered)
        )
        result.update({
            "Status": "Success", "Pattern": pattern, "CL_Center": center,
            "DataCountUsed": len(filtered), "Pattern N": len(sample),
            "Unique Count": unique, "Unique Ratio": unique / len(sample),
            "Skewness": sk, "CB": cb,
            "Kurtosis": kurtosis(sample, fisher=True, bias=False) if unique > 1 else np.nan,
            "Calculation Method": method, "ECDF UCL4": ecdf[0], "ECDF LCL4": ecdf[1],
            "Sigma_Est_Upper": sigma[0], "Sigma_Est_Lower": sigma[1],
            "TightenNeeded": tighten, "Diff_Ratio_%": diff, "Tighten_Threshold_%": threshold,
        })
        try:
            result["PlotFile"] = self.plot_control_chart(
                data.drop(columns="Matching", errors="ignore"),
                pd.Series({**chart_info_row.to_dict(), "Characteristics": characteristic}),
                result["Suggest UCL"], result["Suggest LCL"], result["Static UCL"],
                result["Static LCL"], center, pattern, len(raw), len(filtered),
                output_dir="output_charts_fac",
            )
        except Exception as error:
            result["PlotFile"] = "Plot Failed"
            result["ErrorMessage"] = str(error)
        return result

    def export_results(self, results_df, output_filename=REPORT):
        return super().export_results(results_df, output_filename)

