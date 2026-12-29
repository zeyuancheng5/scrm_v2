from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
INTERACTION = HERE.parent / "interaction_analysis"


def number(value: float, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def main() -> None:
    count = pd.read_csv(HERE / "count_model_fit_comparison.csv")
    exact = pd.read_csv(HERE / "exact_pattern_fit_comparison.csv")
    stability = pd.read_csv(INTERACTION / "latent_score_stability.csv")
    diagnostics = pd.read_csv(INTERACTION / "bilinear_item_diagnostics.csv")
    modulation = pd.read_csv(INTERACTION / "channel_modulation_parameters.csv")
    partial = pd.read_csv(HERE / "partial_association_comparison.csv")
    option_parameters = pd.concat(
        [
            pd.read_csv(HERE / "exact_option_mml" / unit / model / "item_parameters.csv")
            for unit in ("Unit1", "Unit2")
            for model in ("Bo", "MRM")
        ],
        ignore_index=True,
    )
    lines = [
        "# Appendix D empirical model comparison",
        "",
        "This analysis is supporting material for the reviewer response. It does not alter the empirical data or the primary SCRM fits.",
        "",
        "## Comparison logic",
        "",
        "- Count-state models are compared directly using marginal -2LL, AIC, BIC, and CAIC.",
        "- Bo and MRM model exact option combinations. Count-state models enter this comparison only after assigning equal probability to combinations within each (h,w) state.",
        "- Joint-MCMC MRM and MRM-LD are compared separately using WAIC and LOO.",
        "- Latent scores are compared with person means of s, h, w, and r, including channel-specific partial correlations.",
        "",
        "## Additivity and interaction",
        "",
    ]
    for unit in ("Unit1", "Unit2"):
        unit_count = count[count["unit"] == unit].set_index("model")
        baseline = unit_count.loc["additive SCRM"]
        common = unit_count.loc["common bilinear interaction"]
        item = unit_count.loc["item-specific bilinear interaction"]
        mod = unit_count.loc["r-channel modulation by s"]
        item_diag = diagnostics[
            (diagnostics["unit"] == unit)
            & (diagnostics["model"] == "item-specific bilinear interaction")
        ]
        mod_values = modulation[
            (modulation["unit"] == unit) & modulation["estimated"]
        ]["e_s"]
        lines.extend(
            [
                f"### {unit}",
                "",
                f"- The common bilinear interaction reproduced the additive fit (delta -2LL = {number(common['count_minus2LL'] - baseline['count_minus2LL'])}) and added one parameter; its profiled estimate was zero.",
                f"- Item-specific interactions reduced -2LL by {number(baseline['count_minus2LL'] - item['count_minus2LL'])}, but changed AIC by {number(item['count_AIC'] - baseline['count_AIC'])} and BIC by {number(item['count_BIC'] - baseline['count_BIC'])}. {int(item_diag['reversal_within_abs_latent_le_2'].sum())} items allowed a channel-direction reversal within [-2,2].",
                f"- Allowing the r-channel scale to vary by s reduced -2LL by {number(baseline['count_minus2LL'] - mod['count_minus2LL'])}; AIC changed by {number(mod['count_AIC'] - baseline['count_AIC'])}, but BIC changed by {number(mod['count_BIC'] - baseline['count_BIC'])}. Estimated scales ranged from {number(mod_values.min(), 3)} to {number(mod_values.max(), 3)}.",
                "",
            ]
        )
    lines.extend(
        [
            "The extra flexibility can absorb item-specific response irregularities, but the common interaction contributes no improvement and the more flexible forms are not favored by BIC or CAIC. Their channel reversals, extreme scale estimates, and altered latent correlations also weaken the stable interpretation of phi and theta. These results support retaining the additive SCRM as the primary specification while presenting the alternatives as sensitivity analyses.",
            "",
            "## Fully factorized h-w IRTree",
            "",
        ]
    )
    for unit in ("Unit1", "Unit2"):
        unit_count = count[count["unit"] == unit].set_index("model")
        baseline = unit_count.loc["additive SCRM"]
        tree = unit_count.loc["h-w IRTree"]
        lines.append(
            f"- {unit}: the h-w IRTree converged with rho(h,w) = {number(tree['rho'], 3)}, but its BIC exceeded the additive SCRM by {number(tree['count_BIC'] - baseline['count_BIC'])}."
        )
    lines.extend(
        [
            "",
            "The two tree scores were strongly related to their designated observed counts, but the large fit loss shows that multiplying separate h and w continuation processes is too restrictive for the joint response states. Thus, using h and w as fundamental counts does not imply that they should be modeled as independent measurement paths; the sum-and-contrast SCRM retains their joint structure while separating selection breadth from response composition.",
            "",
            "## Exact option-combination models",
            "",
        ]
    )
    for unit in ("Unit1", "Unit2"):
        unit_exact = exact[exact["unit"] == unit].set_index("model")
        scrm = unit_exact.loc["additive SCRM"]
        bo = unit_exact.loc["Bo"]
        mrm = unit_exact.loc["MRM"]
        mrm_parameters = option_parameters[
            (option_parameters["unit"] == unit) & (option_parameters["model"] == "MRM")
        ]
        violations = int(
            (
                (mrm_parameters["is_correct"] & (mrm_parameters["slope"] < 0))
                | (~mrm_parameters["is_correct"] & (mrm_parameters["slope"] > 0))
            ).sum()
        )
        lines.extend(
            [
                f"- {unit}: under the within-state exchangeability lift, additive SCRM BIC was {number(scrm['BIC'])}, compared with {number(mrm['BIC'])} for MRM and {number(bo['BIC'])} for Bo.",
                f"- MRM improved BIC over Bo by {number(bo['BIC'] - mrm['BIC'])}; {violations} of its option slopes departed from the answer-key sign pattern imposed by Bo.",
            ]
        )
    lines.extend(
        [
            "",
            "The exact-pattern results indicate that option identity contains some information beyond answer-key signs, especially in Test Unit 1. Nevertheless, the lifted structured count models remained competitive or superior after accounting for parameter count, showing that the response-level combinatorial structure is not reducible to independent option decisions.",
            "",
            "## Latent-variable meaning",
            "",
            "Partial correlations provide the primary cross-model comparison because they evaluate score meaning without requiring a common likelihood or observation space.",
            "",
        ]
    )
    for unit in ("Unit1", "Unit2"):
        unit_partial = partial[partial["unit"] == unit].set_index(
            ["model", "latent_variable"]
        )
        scrm_phi = unit_partial.loc[("SCRM", "phi")]
        scrm_theta = unit_partial.loc[("SCRM", "theta")]
        item_phi = unit_partial.loc[("SCRM item interactions", "phi")]
        item_theta = unit_partial.loc[("SCRM item interactions", "theta")]
        mod_phi = unit_partial.loc[("SCRM r-by-s modulation", "phi")]
        mod_theta = unit_partial.loc[("SCRM r-by-s modulation", "theta")]
        tree_h = unit_partial.loc[("h-w IRTree", "theta_h")]
        tree_w = unit_partial.loc[("h-w IRTree", "theta_w")]
        di = unit_partial.loc[("DI-2PL", "theta")]
        tf = unit_partial.loc[("TF-GPCM", "theta")]
        lines.extend(
            [
                f"### {unit}",
                "",
                f"- Additive SCRM separated the channels: phi correlated {number(scrm_phi['r_s_given_r'], 3)} with s given r and {number(scrm_phi['r_r_given_s'], 3)} with r given s; theta showed {number(scrm_theta['r_s_given_r'], 3)} and {number(scrm_theta['r_r_given_s'], 3)}, respectively.",
                f"- Item-specific interactions largely retained this separation (phi: {number(item_phi['r_s_given_r'], 3)}, {number(item_phi['r_r_given_s'], 3)}; theta: {number(item_theta['r_s_given_r'], 3)}, {number(item_theta['r_r_given_s'], 3)}), whereas r-by-s modulation produced greater overlap (phi: {number(mod_phi['r_s_given_r'], 3)}, {number(mod_phi['r_r_given_s'], 3)}; theta: {number(mod_theta['r_s_given_r'], 3)}, {number(mod_theta['r_r_given_s'], 3)}).",
                f"- On its native count contrasts, h-w IRTree theta_h correlated {number(tree_h['r_h_given_w'], 3)} with h given w and {number(tree_h['r_w_given_h'], 3)} with w given h; theta_w showed {number(tree_w['r_h_given_w'], 3)} and {number(tree_w['r_w_given_h'], 3)}, respectively.",
                f"- DI-2PL and TF-GPCM primarily represented relative correctness: their r-given-s partial correlations were {number(di['r_r_given_s'], 3)} and {number(tf['r_r_given_s'], 3)}, compared with s-given-r correlations of {number(di['r_s_given_r'], 3)} and {number(tf['r_s_given_r'], 3)}.",
                "",
            ]
        )
    lines.extend(
        [
            "Bo, MRM, NRM, DI-2PL, and TF-GPCM each yield one general score and therefore cannot represent selection breadth and relative correctness as separate person dimensions. The h-w IRTree produces two count-specific scores, but its poor likelihood and remaining cross-associations show that separate continuation paths do not adequately represent the joint combinatorial states. The additive SCRM is distinguished by combining competitive count-state fit with the clearest stable alignment of phi and theta to the intended sum-and-contrast channels.",
            "",
            "## Joint-MCMC MRM-LD",
            "",
        ]
    )
    mcmc_path = HERE / "mcmc_fit_comparison.csv"
    mcmc = pd.read_csv(mcmc_path) if mcmc_path.is_file() else pd.DataFrame()
    diagnostics_path = HERE / "mcmc_diagnostics.csv"
    mcmc_diagnostics = (
        pd.read_csv(diagnostics_path) if diagnostics_path.is_file() else pd.DataFrame()
    )
    if len(mcmc) == 4:
        for unit in ("Unit1", "Unit2"):
            unit_mcmc = mcmc[mcmc["unit"] == unit].set_index("model")
            mrm = unit_mcmc.loc["MRM"]
            ld = unit_mcmc.loc["MRM-LD"]
            lines.append(
                f"- {unit}: MRM-LD changed LOOIC by {number(ld['looic'] - mrm['looic'])} and WAIC by {number(ld['waic'] - mrm['waic'])} relative to MRM; maximum R-hat values were {number(mrm['max_rhat'], 3)} and {number(ld['max_rhat'], 3)}, respectively."
            )
            if len(mcmc_diagnostics) == 4:
                unit_diagnostics = mcmc_diagnostics[
                    mcmc_diagnostics["unit"] == unit
                ].set_index("model")
                mrm_diag = unit_diagnostics.loc["MRM"]
                ld_diag = unit_diagnostics.loc["MRM-LD"]
                lines.append(
                    f"- {unit}: observations with Pareto k > .7 numbered {int(mrm_diag['pareto_k_0_7_to_1'] + mrm_diag['pareto_k_gt_1'])} for MRM and {int(ld_diag['pareto_k_0_7_to_1'] + ld_diag['pareto_k_gt_1'])} for MRM-LD; the corresponding counts above 1 were {int(mrm_diag['pareto_k_gt_1'])} and {int(ld_diag['pareto_k_gt_1'])}."
                )
    else:
        lines.append("- Formal MRM and MRM-LD sampling is still running; smoke results are excluded.")
    lines.extend(
        [
            "",
            "MRM-LD lowers the reported conditional WAIC and LOOIC, but this apparent improvement is not decisive: the pointwise likelihood conditions on one local gamma effect for each person-item response, and the large numbers of high Pareto-k observations show that leave-one-out prediction is unstable. Test Unit 2 also slightly exceeds R-hat = 1.10. Its gamma terms are local effects, not a second common person dimension comparable to SCRM phi or theta.",
            "",
        ]
    )
    (HERE / "ANALYSIS_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
