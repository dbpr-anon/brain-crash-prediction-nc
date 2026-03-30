"""
Extra analyses for NC manuscript:
1. Sex-specific crash prevalence by age group
2. Within-age-band age effect on crash risk (logistic regression + point-biserial)

Crash columns: Accident01-06 = Tct.1-6, AccidentAll = All.Tct
Sex: 0 = female, 1 = male (to be verified)
Age: continuous integer
"""
import os
import pandas as pd
import numpy as np
from scipy import stats
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def main():
    # Load data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'neuro_crash_features.xlsx')
    df = pd.read_excel(data_path)

    # Filter to study age range 30-69
    df = df[(df['Age'] >= 30) & (df['Age'] <= 69)].copy()
    print(f"Total after age filter: {len(df)}")

    # Verify sex coding: check if Sex=1 count matches ~4580 (males)
    print(f"Sex=1 count: {(df['Sex']==1).sum()}, Sex=0 count: {(df['Sex']==0).sum()}")
    # From manuscript: 4,580 males. Sex=1 should be male.

    # Define age groups
    def age_group(age):
        if 30 <= age <= 39: return '30-39'
        elif 40 <= age <= 49: return '40-49'
        elif 50 <= age <= 59: return '50-59'
        elif 60 <= age <= 69: return '60-69'
        return None

    df['AgeGroup'] = df['Age'].apply(age_group)

    # Map sex
    df['SexLabel'] = df['Sex'].map({1: 'Male', 0: 'Female'})

    # Crash column mapping
    crash_map = {
        'AccidentAll': 'All.Tct',
        'Accident01': 'Tct.1 (Parking)',
        'Accident02': 'Tct.2 (Intersection)',
        'Accident03': 'Tct.3 (Rear-end)',
        'Accident04': 'Tct.4 (Post-parking)',
        'Accident05': 'Tct.5 (Wall/rail)',
        'Accident06': 'Tct.6 (Lane-change)',
    }

    # ============================================================
    # ANALYSIS 1: Sex-specific crash prevalence by age group
    # ============================================================
    print("\n" + "="*70)
    print("ANALYSIS 1: SEX-SPECIFIC CRASH PREVALENCE BY AGE GROUP")
    print("="*70)

    results1 = []
    for ag in ['30-39', '40-49', '50-59', '60-69']:
        for sex_val, sex_label in [(1, 'Male'), (0, 'Female')]:
            sub = df[(df['AgeGroup'] == ag) & (df['Sex'] == sex_val)]
            n = len(sub)
            n_crash = sub['AccidentAll'].sum()
            prev = n_crash / n * 100 if n > 0 else 0
            results1.append({
                'AgeGroup': ag, 'Sex': sex_label,
                'N': n, 'N_crash': int(n_crash),
                'Prevalence_%': round(prev, 1)
            })

    df_prev = pd.DataFrame(results1)
    print("\nCrash prevalence (All.Tct) by sex and age group:")
    print(df_prev.to_string(index=False))

    # Chi-square test for sex difference within each age group
    print("\nChi-square tests for sex difference in crash prevalence:")
    for ag in ['30-39', '40-49', '50-59', '60-69']:
        sub = df[df['AgeGroup'] == ag]
        ct = pd.crosstab(sub['Sex'], sub['AccidentAll'])
        chi2, p, dof, expected = stats.chi2_contingency(ct)
        m_prev = df_prev[(df_prev['AgeGroup']==ag) & (df_prev['Sex']=='Male')]['Prevalence_%'].values[0]
        f_prev = df_prev[(df_prev['AgeGroup']==ag) & (df_prev['Sex']=='Female')]['Prevalence_%'].values[0]
        print(f"  {ag}: Male {m_prev}% vs Female {f_prev}%, chi2={chi2:.3f}, p={p:.4f}")

    # Overall sex difference
    ct_all = pd.crosstab(df['Sex'], df['AccidentAll'])
    chi2_all, p_all, _, _ = stats.chi2_contingency(ct_all)
    m_overall = df[df['Sex']==1]['AccidentAll'].mean()*100
    f_overall = df[df['Sex']==0]['AccidentAll'].mean()*100
    print(f"  Overall: Male {m_overall:.1f}% vs Female {f_overall:.1f}%, chi2={chi2_all:.3f}, p={p_all:.4f}")

    # Per crash type
    print("\n\nPer crash type prevalence by sex (all ages combined):")
    for acc_col, label in crash_map.items():
        m_p = df[df['Sex']==1][acc_col].mean()*100
        f_p = df[df['Sex']==0][acc_col].mean()*100
        ct = pd.crosstab(df['Sex'], df[acc_col])
        chi2, p, _, _ = stats.chi2_contingency(ct)
        sig = "*" if p < 0.05 else ""
        print(f"  {label}: Male {m_p:.1f}% vs Female {f_p:.1f}%, chi2={chi2:.2f}, p={p:.4f} {sig}")

    # ============================================================
    # ANALYSIS 2: WITHIN-AGE-BAND AGE EFFECT
    # ============================================================
    print("\n" + "="*70)
    print("ANALYSIS 2: WITHIN-AGE-BAND AGE EFFECT ON CRASH RISK")
    print("="*70)

    from scipy.stats import pointbiserialr

    print("\nPoint-biserial correlation (Age vs AccidentAll) within each age band:")
    for ag in ['30-39', '40-49', '50-59', '60-69']:
        sub = df[df['AgeGroup'] == ag]
        r, p = pointbiserialr(sub['AccidentAll'], sub['Age'])
        n = len(sub)
        print(f"  {ag} (n={n}): r = {r:.4f}, p = {p:.4f}")

    # Logistic regression: Age predicting crash within each band
    from statsmodels.api import Logit
    import statsmodels.api as sm

    print("\nLogistic regression (Age -> AccidentAll) within each age band:")
    for ag in ['30-39', '40-49', '50-59', '60-69']:
        sub = df[df['AgeGroup'] == ag].copy()
        X = sm.add_constant(sub['Age'].values)
        y = sub['AccidentAll'].values
        try:
            model = Logit(y, X).fit(disp=0)
            coef = model.params[1]
            p = model.pvalues[1]
            or_val = np.exp(coef)
            ci = np.exp(model.conf_int()[1])
            print(f"  {ag}: OR = {or_val:.3f} (95% CI: {ci[0]:.3f}-{ci[1]:.3f}), p = {p:.4f}")
        except Exception as e:
            print(f"  {ag}: Error - {e}")

    # Also check mean age of crash vs no-crash within each band
    print("\nMean age: crash vs no-crash within each band:")
    for ag in ['30-39', '40-49', '50-59', '60-69']:
        sub = df[df['AgeGroup'] == ag]
        crash_ages = sub[sub['AccidentAll']==1]['Age']
        nocrash_ages = sub[sub['AccidentAll']==0]['Age']
        t, p = stats.ttest_ind(crash_ages, nocrash_ages)
        print(f"  {ag}: Crash mean={crash_ages.mean():.2f} vs No-crash mean={nocrash_ages.mean():.2f}, t={t:.3f}, p={p:.4f}")

    # Save results to CSV for reference
    out_path = os.path.join(
        os.path.dirname(__file__), '..', 'output', 'postprocessed', 'sex_crash_prevalence.csv'
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_prev.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
