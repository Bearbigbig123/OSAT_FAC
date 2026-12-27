"""Facility control limits. All side-indexed pairs are ordered upper, lower."""
from decimal import Decimal

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, yeojohnson

from chart_limit_rules import normalized_characteristic
from CL_limit_class import CLTightenCalculator


TAIL = norm.cdf(-4) * 100
SIGN = np.array([1., -1.])
DISCRETE = {"Attribute", "Constant", "Near Constant"}
REPORT = "FAC_Control_Limit_Results.xlsx"


def number(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return np.nan
    return value if np.isfinite(value) else np.nan


class FACControlLimitCalculator(CLTightenCalculator):
    use_skew_outlier_filter = False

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
        if pattern == "Normal":
            unique = len(np.unique(values))
            if unique <= 250 and unique / len(values) < 0.2:
                pattern = "Near Normal"
            elif kurtosis(values, fisher=True, bias=False) >= 0.8:
                pattern = "Normal Kurt"
        return pattern, sk, cb

    def estimate(self, values, pattern, resolution, active):
        center = np.median(values)
        ecdf = np.full(2, np.nan)
        if pattern == "Normal":
            center = np.mean(values)
            sigma = np.full(2, np.std(values, ddof=1))
            method = "Sample Std"
        elif pattern in ("Skew-Right", "Skew-Left"):
            sigma = np.array(self.compute_robust_sigma(values))
            method = "Robust Sigma"
        elif pattern in DISCRETE:
            bounds = np.percentile(values, [99.73, 0.27]) + SIGN * (resolution or 0)
            sigma = SIGN * (bounds - center) / 6.0
            method = "P99.73 / P0.27 ± 1 Resolution"
        elif pattern in ("Bimodal", "Near Normal", "Normal Kurt"):
            percentiles = np.array([100 - TAIL, TAIL])
            ecdf[active] = np.percentile(values, percentiles[active])
            sigma = SIGN * (ecdf - center) / 4
            method = "ECDF 4 sigma"
        else:
            raise ValueError(f"Unknown FAC pattern: {pattern}")
        sigma[~active] = np.nan
        return center, sigma, ecdf, method

    def adjust(self, raw, center, sigma, original, active, resolution, detection, digit=None, *, pattern=None):
        # Apply precision before capping so rounding cannot widen original limits.
        digits = max(0, -Decimal(str(resolution)).normalize().as_tuple().exponent) if resolution else None
        if digit is not None:
            digits = digit + 1
        constraints = set()

        def limits(k):
            pair = center + SIGN * sigma * k
            if digits is not None:
                pair = np.array([round(float(limit), digits) for limit in pair])
            if np.isfinite(detection) and pair[0] < detection:
                pair[0] = detection
                constraints.add("DetectionLimit")
            capped = active & (SIGN * (pair - original) > 0)
            if capped.any():
                constraints.add("Original CL Constraint")
            pair[capped | ~active] = original[capped | ~active]
            return pair

        def counts(pair):
            return np.array([np.count_nonzero(raw > pair[0]) if active[0] else 0,
                             np.count_nonzero(raw < pair[1]) if active[1] else 0])

        def exceeds(count):
            return count >= 24 or count / len(raw) >= 0.03

        k = np.array([6, 6])
        static = current = limits(k)
        if active.all() and static[0] < static[1]:
            constraints.add("No overlap - retained original")
            static = current = original.copy()
        resolution_cap = None
        if pattern in DISCRETE and resolution is not None and np.isfinite(resolution) and resolution > 0:
            step = Decimal(str(resolution))
            resolution_cap = static.copy()
            for side in np.flatnonzero(active):
                offset = step if side == 0 else -step
                resolution_cap[side] = float(Decimal(str(static[side])) + offset)
        ooc = counts(current)
        history = []
        while exceeds(ooc.sum()):
            eligible = []
            for side in np.flatnonzero(active & (ooc > 0)):
                if current[side] == original[side]:
                    constraints.add("Original CL Constraint")
                elif resolution_cap is not None and current[side] == resolution_cap[side]:
                    constraints.add("1 Resolution")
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
            current = limits(k)
            if resolution_cap is not None:
                capped = active & (SIGN * (current - resolution_cap) >= 0)
                if capped.any():
                    constraints.add("1 Resolution")
                    current[capped] = resolution_cap[capped]
            ooc = counts(current)
            history.append(f"{'UL'[side]}{k[side]} ({ooc.sum()})")

        if active.all() and current[0] < current[1]:
            # No usable intersection between the proposed and original ranges.
            constraints.add("No overlap - retained original")
            current = original.copy()
            ooc = counts(current)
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
            "Ori_OOC_Count": counts(original).sum(), "Static_OOC_Count": counts(static).sum(),
            "Upper OOC Before": counts(static)[0], "Lower OOC Before": counts(static)[1],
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
        digit = number(result.get("digit"))
        digit = int(digit) if digit >= 0 and digit.is_integer() else None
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
        sample = self.data_prep_for_pattern(raw)
        if len(sample) < 4:
            sample = raw
        pattern, sk, cb = self.pattern_diagnosis(sample, resolution)
        filtered = self.outlier_filter(raw, pattern)
        if len(filtered) < 4:
            filtered = raw
        center, sigma, ecdf, method = self.estimate(filtered, pattern, resolution, active)
        detection = number(result.get("DetectionLimit")) if characteristic == "Smaller" else np.nan
        result.update(self.adjust(raw, center, sigma, original, active, resolution, detection, digit, pattern=pattern))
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

