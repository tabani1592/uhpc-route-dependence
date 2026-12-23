# =====================================================================
# UHPC route-dependence review  -  reproduce all results, figures and reviewer checks (one cell)
# Input : data/UHPC_master_data.xlsx
# Output: results/  (CSV tables, PNG figures, key_numbers_combined.txt)
# Run:   python code/reproduce_all.py   (from the repository root), or paste into one Jupyter cell started there.
# Needs: pandas, numpy, scipy, statsmodels, matplotlib, openpyxl, tqdm
# =====================================================================
import os
try:
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root when run as a script
except NameError:
    BASE = os.getcwd()                                                    # in Jupyter: start in the repository root

import os, re, glob, time, warnings
import numpy as np, pandas as pd
import matplotlib; import matplotlib.ticker; import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings('ignore')
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


STEPS = ['Load master Excel', 'Rebuild route pairs', 'Carbon intensity', 'Descriptive numbers', 'Figures', 'New Table 2', 'Sensitivity of headline', 'Regression to the mean', 'Specimen-size regression', 'Pair-level model', 'Strength models', 'Dose-response', 'Factorial 28 d', 'Table 2 main', 'Coefficient tables', 'Factorial + 200 C check', 'Counts + Table S3', 'Carbon', 'Descriptive by specimen', 'Fig. 5 forest', 'Dependence checks', 'Heat factor CIs', 'Factorial pooling', 'Round 3 checks', 'Carbon sensitivity']
bar = tqdm(total=len(STEPS), desc='Steps', unit='step',
           bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed} spent, {remaining} left]') if tqdm else None
T0 = time.time()
def step(name):
    if bar: bar.set_postfix_str(name); bar.update(1)
    else: print(f'{name}  ({time.time()-T0:.0f} s)')
heat = ['Steam/hot >=80C', 'Steam/hot 40-79C', 'Oven/dry heat', 'Autoclave']
def pg2(p):
    p = str(p).lower()
    if p == 'compressive': return 'C'
    if 'flex' in p and 'first' not in p and 'lop' not in p: return 'F'
    if 'split' in p: return 'SP'
    if 'tens' in p and 'crack' not in p: return 'DT'
    return 'X'
def reftype(s):
    s = ' '.join(s.astype(str)).lower()
    if re.search(r'water|moist|fog|standard|lime|95', s): return 'water'
    if re.search(r'air|ambient|natural|sealed|room', s): return 'air'
    return 'other'

KEY = []                                   # key numbers collected for the text file
def note(*a):
    s = ' '.join(str(x) for x in a); KEY.append(s); print(s)

# ---------------------------------------------------------------- 1. load
hits = glob.glob(os.path.join(BASE, '**', 'UHPC_master_data.xlsx'), recursive=True)
assert hits, 'UHPC_master_data.xlsx not found under BASE'
XL = hits[0]; OUT = os.path.join(BASE, 'results'); os.makedirs(OUT, exist_ok=True); os.chdir(OUT)
S = pd.read_excel(XL, sheet_name=None)
r = pd.concat([S[k] for k in ['Compressive', 'Flexural', 'Direct tension', 'Splitting & DEWS', 'Elastic modulus', 'Other']],
              ignore_index=True)
c = S['Contrast_groups']; m = S['Mixes'].drop_duplicates('Mix_UID')
CV = S['Combined_values']; RP_saved = S['Route_pairs']
note('Input file:', XL)
note('Value rows', len(r), '| mixes', len(m), '| contrast groups', c.Contrast_group_ID.nunique())
step('Load master Excel')

# ---------------------------------------------------------------- 2. route pairs (same rules as build_effects)
r['grp'] = r['Contrast_group_ID']
fam = c.drop_duplicates('Contrast_group_ID').set_index('Contrast_group_ID')['Factor_varied']
def family(f):
    f = str(f)
    if 'Curing' in f: return 'Curing'
    if 'Placement' in f: return 'Placement'
    if 'test method' in f: return 'Test method'
    return 'Specimen'
g = r.dropna(subset=['grp']).copy()
g['family'] = g.grp.map(fam).map(family)
g['Value'] = pd.to_numeric(g.Value, errors='coerce'); g = g.dropna(subset=['Value'])
g = g[~g.Property.astype(str).str.contains('factor|Elastic|strain', case=False)]
HEAT = r'steam|heat|autoclav|oven|thermal|electro|hot'
def is_ref_cur(row):
    ct = str(row.Curing_type).lower(); T = row.Curing_T_C
    return not re.search(HEAT, ct) and (pd.isna(T) or 15 <= float(T) <= 30) and 'carbon' not in ct
def curlevel(row):
    ct = str(row.Curing_type).lower(); T = row.Curing_T_C
    if 'autoclav' in ct: return 'Autoclave'
    if 'electro' in ct: return 'Electro-thermal'
    if 'oven' in ct or 'dry heat' in ct or 'heat (dry)' in ct: return 'Oven/dry heat'
    if 'carbon' in ct: return 'Carbonation'
    if re.search(HEAT, ct):
        try: T = float(T)
        except: T = np.nan
        return 'Steam/hot >=80C' if (np.isnan(T) or T >= 80) else 'Steam/hot 40-79C'
    try:
        T = float(T)
        if T < 15: return 'Low temp <15C'
        if T > 30: return 'Warm 31-79C (non-steam)'
    except: pass
    if 'air' in ct or 'natural' in ct or 'room' in ct: return 'Ambient air'
    return 'Standard/water'
out = []
groups = list(g.groupby(['grp', 'Property']))
for (grp, prop), d in (tqdm(groups, desc='Contrast groups', leave=False) if tqdm else groups):
    fm = d.family.iloc[0]
    if fm == 'Curing':
        d = d.assign(ref=d.apply(is_ref_cur, axis=1)); refs = d[d.ref]
        if refs.empty: continue
        for _, row in d[~d.ref].iterrows():
            same = refs[refs.Test_age_d == row.Test_age_d]; matched = not same.empty
            dist = refs.Test_age_d.astype(float).fillna(28).sub(28).abs()
            rr = same if matched else refs[dist == dist.min()]
            rv = rr.Value.mean()
            out.append(dict(Paper_ID=row.Paper_ID, Mix_UID=row.Mix_UID, grp=grp, family=fm, Property=prop, level=curlevel(row),
                            T=row.Curing_T_C, dur=row.Curing_duration_h, age=row.Test_age_d, ref_age=rr.Test_age_d.iloc[0],
                            matched=matched, ref_val=rv, val=row.Value, lnR=np.log(row.Value / rv),
                            ref_type=reftype(rr.Curing_type), src=str(row.Value_source) + '|' + '|'.join(rr.Value_source.astype(str))))
    elif fm == 'Placement':
        refs = d[d.Placement == 'Cast']
        for _, row in d[d.Placement == 'Sprayed'].iterrows():
            same = refs[refs.Test_age_d == row.Test_age_d]
            if same.empty: continue
            out.append(dict(Paper_ID=row.Paper_ID, Mix_UID=row.Mix_UID, grp=grp, family=fm, Property=prop, level='Sprayed vs cast',
                            age=row.Test_age_d, ref_age=row.Test_age_d, matched=True, ref_val=same.Value.mean(), val=row.Value,
                            lnR=np.log(row.Value / same.Value.mean()), src=str(row.Value_source)))
    elif fm == 'Specimen':
        d = d.copy(); d['Dim1_mm'] = pd.to_numeric(d.Dim1_mm, errors='coerce')
        cube100 = d[(d.Specimen_shape.astype(str).str.contains('Cube')) & (d.Dim1_mm.between(99, 101))]
        ref = cube100 if not cube100.empty else (d.loc[[(d.Dim1_mm - 100).abs().idxmin()]] if d.Dim1_mm.notna().any() else None)
        if ref is None or ref.empty: continue
        for i, row in d.drop(ref.index).iterrows():
            out.append(dict(Paper_ID=row.Paper_ID, Mix_UID=row.Mix_UID, grp=grp, family=fm, Property=prop,
                            level=f"{row.Specimen_shape} {row.Dim1_mm:g}" if pd.notna(row.Dim1_mm) else str(row.Specimen_shape),
                            shape=row.Specimen_shape, dim=row.Dim1_mm, age=row.Test_age_d, matched=True,
                            ref_val=ref.Value.mean(), val=row.Value, lnR=np.log(row.Value / ref.Value.mean()), src=str(row.Value_source)))
E = pd.DataFrame(out)
tm_ = []; mg = g[g.family == 'Test method']
for (grp, age), d in mg.groupby(['grp', mg.Test_age_d.fillna(-1)]):
    dt = d[d.Property.str.contains(r'Direct tension peak|Direct tension \(briquette\)', regex=True)]
    if dt.empty: dt = d[d.Property.str.contains('Direct tension')]
    if dt.empty: continue
    ref = dt.Value.mean()
    for _, row in d.iterrows():
        p = row.Property
        if re.search(r'Splitting|Flexural MOR|DEWS splitting peak', p):
            kind = 'Splitting' if 'Splitting' in p else ('DEWS' if 'DEWS' in p else 'Flexural MOR')
            tm_.append(dict(Paper_ID=row.Paper_ID, Mix_UID=row.Mix_UID, grp=grp, family='Test method', Property=p,
                            level=kind + ' / direct', dim=row.Dim1_mm, age=row.Test_age_d, matched=True, ref_val=ref,
                            val=row.Value, lnR=np.log(row.Value / ref), src=str(row.Value_source)))
E = pd.concat([E, pd.DataFrame(tm_)], ignore_index=True)
mm = m.set_index('Mix_UID')
for col in ['wb_CSF', 'wb_allbinder', 'wb_printed', 'SF_pct_binder', 'Fibre_Vf_pct']:
    E[col] = E.Mix_UID.map(pd.to_numeric(mm[col], errors='coerce')) if col in mm else np.nan
E['R'] = np.exp(E.lnR); E = E[np.isfinite(E.lnR)].copy()
E.to_csv('route_pairs_rebuilt.csv', index=False)
note('Route pairs rebuilt:', len(E), 'pairs,', E.Paper_ID.nunique(), 'studies,', E.Mix_UID.nunique(), 'mixtures',
     '| saved sheet has', len(RP_saved[np.isfinite(RP_saved.lnR)]), 'pairs')
note(E.groupby('family').agg(pairs=('lnR', 'size'), studies=('Paper_ID', 'nunique')).to_string())
step('Rebuild route pairs')

# ---------------------------------------------------------------- 3. Table 2
rng = np.random.default_rng(7)
rng = np.random.default_rng(7)
def pool(d):
    s = d.groupby('Paper_ID').lnR.median()
    b = [np.median(rng.choice(s.values, len(s))) for _ in range(2000)] if len(s) > 1 else [s.iloc[0]] * 2
    return dict(studies=len(s), mixtures=d.Mix_UID.nunique(), pairs=len(d), R=np.exp(np.median(s)),
                lo=np.exp(np.percentile(b, 2.5)), hi=np.exp(np.percentile(b, 97.5)), up=100 * (d.lnR > 0).mean())
def pg(p):
    p = str(p).lower()
    return 'C' if p == 'compressive' else 'F' if ('flex' in p and 'first' not in p and 'lop' not in p) else \
           'T' if (('tens' in p and 'crack' not in p) or 'split' in p) else 'X'
E['pg'] = E.Property.map(pg)

# =====================================================================  PHASE 1, PART 1  (new analyses)
E['pg'] = E.Property.map(pg2)
E['fig'] = E.src.astype(str).str.contains('Figure', case=False)
E['agen'] = pd.to_numeric(E.age, errors='coerce')
rng = np.random.default_rng(7)
rng = np.random.default_rng(7)                       # ONE seeded generator, used in fixed order

def mom(d, B=10000):                                 # old estimator: median of study medians + bootstrap
    s = d.groupby('Paper_ID').lnR.median().values
    if len(s) < 2: return np.exp(s[0]), np.nan, np.nan
    b = np.median(rng.choice(s, (B, len(s))), axis=1)
    return np.exp(np.median(s)), np.exp(np.percentile(b, 2.5)), np.exp(np.percentile(b, 97.5))

def ml3(d):                                          # three-level model: pairs in mixtures in studies (REML)
    k = d.Paper_ID.nunique(); o = dict(k=k, mixtures=d.Mix_UID.nunique(), pairs=len(d))
    sm = d.groupby('Paper_ID').lnR.median()
    o['study_range'] = f'{np.exp(sm.min()):.2f}-{np.exp(sm.max()):.2f}'
    o['MoM'], o['MoM_lo'], o['MoM_hi'] = mom(d)
    if k < 2 or len(d) < 4: return o
    try:
        f = smf.mixedlm('lnR ~ 1', d, groups='Paper_ID', re_formula='1',
                        vc_formula={'mix': '0+C(Mix_UID)'}).fit(reml=True)
    except Exception as ex:
        o['note'] = 'fit failed'; return o
    b, se = f.fe_params.iloc[0], f.bse_fe.iloc[0]
    t2 = float(f.cov_re.iloc[0, 0]); m2 = float(np.atleast_1d(f.vcomp)[0]) if len(np.atleast_1d(f.vcomp)) else 0.
    if not np.isfinite(se):                          # study variance at zero: refit as two-level (pairs in mixtures)
        f = smf.mixedlm('lnR ~ 1', d, groups='Mix_UID').fit(reml=True)
        b, se = f.fe_params.iloc[0], f.bse_fe.iloc[0]; t2 = 0.; m2 = float(f.cov_re.iloc[0, 0]); o['note'] = 'two-level (tau_study = 0)'
    tq = stats.t.ppf(.975, k - 1)
    o.update(R=np.exp(b), tau_study=np.sqrt(t2), sd_mix=np.sqrt(m2), sd_resid=np.sqrt(f.scale))
    if k >= 5: o.update(lo=np.exp(b - tq * se), hi=np.exp(b + tq * se))
    if k >= 10:
        s = np.sqrt(se**2 + t2 + m2); o.update(PI_lo=np.exp(b - tq * s), PI_hi=np.exp(b + tq * s))
    return o



# ---------------------------------------------------------------- 7. carbon intensity
M = m.copy()
f = lambda c_: pd.to_numeric(M[c_], errors='coerce').fillna(0) if c_ in M else 0
EF = {'Cement_kg': (0.82, 0.735, 0.85), 'SF_kg': (0.02, 0.02, 0.35), 'FlyAsh_kg': (0.008, 0.008, 0.05), 'FA_kg': (0.008, 0.008, 0.05),
      'Slag_kg': (0.083, 0.07, 0.15), 'MK_kg': (0.33, 0.2, 0.4), 'Sand_kg': (0.0025, 0.0025, 0.0117), 'QuartzPowder_kg': (0.023, 0.01, 0.05),
      'Quartz_kg': (0.023, 0.01, 0.05), 'LimestonePowder_kg': (0.01, 0.005, 0.03), 'SP_kg': (0.72, 0.72, 3.09), 'Fibre_kg': (1.49, 1.4965, 2.31)}
fk = f('Fibre_kg'); M['Fibre_kg_eff'] = np.where(fk > 0, fk, pd.to_numeric(M.Fibre_Vf_pct, errors='coerce').fillna(0) * 78.5)
ok = f('Cement_kg') > 0
for i, labb in enumerate(['co2', 'co2_lo', 'co2_hi']):
    M[labb] = sum((M['Fibre_kg_eff'] if k == 'Fibre_kg' else f(k)) * v[i] for k, v in EF.items())
M.loc[~ok, ['co2', 'co2_lo', 'co2_hi']] = np.nan
Uc = CV[CV.pc == 'C'].groupby('Mix_UID').v.max().rename('fc')   # highest compressive value of each mix, any age
X = M.set_index('Mix_UID')[['Paper_ID', 'co2', 'co2_lo', 'co2_hi']].join(Uc, how='inner').dropna(subset=['co2', 'fc'])
X['ci'] = X.co2 / X.fc; X.reset_index().to_csv('Carbon_intensity_by_mix.csv', index=False)
note('\nCARBON: material intensity', len(X), 'mixes,', X.Paper_ID.nunique(), 'studies; median', round(X.ci.median(), 2),
     'kg CO2/m3/MPa; r(fc, intensity) =', round(np.corrcoef(X.fc, X.ci)[0, 1], 2))
Hp = E[(E.family == 'Curing') & E.level.isin(heat) & (E.Property == 'Compressive')].merge(M[['Mix_UID', 'co2', 'co2_hi']], on='Mix_UID').dropna(subset=['co2'])
h = Hp[Hp.matched.astype(bool) & (pd.to_numeric(Hp.age, errors='coerce') >= 28)]
rows_c = []
for cur_kg in [12.9, 25.7, 51.4]:
    d_ = 100 * (((h.co2 + cur_kg) / h.val) / (h.co2 / h.ref_val) - 1); s_ = d_.groupby([h.level, h.Paper_ID]).median()
    for lv_, v_ in s_.groupby(level=0):
        rows_c.append(dict(curing_kgCO2_m3=cur_kg, route=lv_, median_change_pct=v_.median(), studies=len(v_), studies_worse=(v_ > 0).sum()))
CT = pd.DataFrame(rows_c); CT.round(1).to_csv('Carbon_heat_tradeoff.csv', index=False)
note(CT.round(1).to_string(index=False))
h = h.assign(cur_kg=49.27 * pd.to_numeric(h.dur, errors='coerce').fillna(72) / 72 * 0.521)
s_base = (100 * (((h.co2 + h.cur_kg) / h.val) / (h.co2 / h.ref_val) - 1)).groupby([h.level, h.Paper_ID]).median()
step('Carbon intensity')

# ---------------------------------------------------------------- 8. descriptive numbers (Figs 2-4, 6-8, 10, 13)
Al = CV.copy(); Al['v'] = pd.to_numeric(Al.v, errors='coerce'); Al['age'] = pd.to_numeric(Al.age, errors='coerce')
Al['Vf'] = pd.to_numeric(Al.Vf, errors='coerce')
late = Al[(Al.age >= 28) | Al.age.isna()]
C_ = late[late.pc == 'C']; F_ = late[late.pc == 'F']; DT_ = late[late.pc == 'DT']
q = lambda s: f'median {s.median():.1f}, IQR {s.quantile(.25):.1f}-{s.quantile(.75):.1f}, range {s.min():.1f}-{s.max():.1f}'
note('\nDESCRIPTIVE (values at 28 d or later, or age not stated)')
note('Compressive:', len(C_), 'values,', C_.Paper_ID.nunique(), 'studies,', C_.Mix_UID.nunique(), 'mixes;', q(C_.v))
note('Flexural   :', len(F_), 'values,', F_.Paper_ID.nunique(), 'studies;', q(F_.v))
note('Direct tens:', len(DT_), 'values,', DT_.Paper_ID.nunique(), 'studies;', q(DT_.v))
mx = C_.groupby('Paper_ID').v.max()
note('Below 150 MPa:', (C_.v < 150).sum(), f'({100*(C_.v<150).mean():.0f}%);  studies never reaching 150:', (mx < 150).sum(),
     '; never reaching 120:', (mx < 120).sum())
order = [o for o in ['Ambient/water', 'Heat-cured', 'Cold-cured', 'Not reported'] if (C_.cur == o).any()]
note('Compressive by curing class:', {o: (round(C_[C_.cur == o].v.median(), 1), len(C_[C_.cur == o]), C_[C_.cur == o].Paper_ID.nunique()) for o in order})
note('Direct tension by curing class:', {o: round(DT_[DT_.cur == o].v.median(), 1) for o in DT_.cur.unique()})
e = late[late.pc == 'E']; cc = C_.groupby('Mix_UID').v.median(); e = e.assign(fc=e.Mix_UID.map(cc)).dropna(subset=['fc'])
note('Modulus:', len(e), 'values,', e.Paper_ID.nunique(), 'studies; E/Graybeal', round((e.v / (3.84 * np.sqrt(e.fc))).median(), 2),
     '; E/fib', round((e.v / (21.5 * (e.fc / 10) ** (1 / 3))).median(), 2), '; share fib overestimates',
     round(((e.v / (21.5 * (e.fc / 10) ** (1 / 3))) < 1).mean(), 2))
tm = E[E.family == 'Test method']
note('Indirect vs direct:', len(tm), 'comparisons,', tm.Paper_ID.nunique(), 'studies; ratio', round(tm.R.min(), 2), '-', round(tm.R.max(), 2))
med = late.groupby(['Mix_UID', 'pc']).v.median().unstack()
rat = {k: (med[k] / med['C']).dropna() for k in ['DT', 'SP', 'F'] if k in med}
for k in ['DT', 'SP', 'F']:
    r_ = rat[k][(rat[k] > 0) & (rat[k] < 0.6)]
    note(f'Ratio {k}/C: median {r_.median():.3f}, {len(r_)} mixes, {late[(late.pc==k)&late.Mix_UID.isin(r_.index)].Paper_ID.nunique()} studies')
for k in ['C', 'F', 'DT']:
    d = late[(late.pc == k) & late.Vf.notna()]; rr = []
    for (p_, cu_), g_ in d.groupby(['Paper_ID', 'cur']):
        s_ = g_.groupby('Vf').v.median()
        if len(s_) >= 2 and s_.index.min() == 0: rr.append(s_.iloc[-1] / s_.iloc[0])
    if rr: note(f'Within-study fibre series {k}: {len(rr)} series, ratio {min(rr):.2f}-{max(rr):.2f}, median {np.median(rr):.2f}')
note('Studies by number of properties reported:', late.groupby('Paper_ID').pc.nunique().value_counts().sort_index().to_dict(),
     '| studies with any value:', late.Paper_ID.nunique())
step('Descriptive numbers')

# ---------------------------------------------------------------- 9. figures
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300,
                     'savefig.bbox': 'tight', 'legend.frameon': False, 'font.family': 'sans-serif'})
col = {'Ambient/water': '#4C72B0', 'Heat-cured': '#C44E52', 'Cold-cured': '#55A868', 'Not reported': '#8C8C8C'}
mk = {'Ambient/water': 'o', 'Heat-cured': 's', 'Cold-cured': '^', 'Not reported': 'D'}
names = {'DT': 'Direct tension', 'SP': 'Splitting', 'F': 'Flexural'}
def letter(ax, l, dx=-0.18): ax.text(dx, 1.04, l, transform=ax.transAxes, fontweight='bold', fontsize=9)
figs = []
# Fig 2
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for a, (k, bins, lab) in zip(axs, [('C', np.arange(40, 280, 10), 'Compressive'), ('F', np.arange(0, 80, 3), 'Flexural'), ('DT', np.arange(0, 22, 1), 'Direct tensile')]):
    d = late[late.pc == k]; bottom = np.zeros(len(bins) - 1)
    for o in order:
        hh, _ = np.histogram(d[d.cur == o].v, bins); a.bar(bins[:-1], hh, width=np.diff(bins), bottom=bottom, align='edge', color=col[o], label=o, lw=0); bottom += hh
    a.axvline(d.v.median(), color='k', lw=1, ls='--'); a.set_xlabel(f'{lab} strength (MPa)')
    a.set_title(f'{len(d)} values, {d.Paper_ID.nunique()} studies\nmedian {d.v.median():.1f} MPa', loc='left')
axs[0].set_ylabel('Number of values'); axs[0].legend(loc='upper right')
for a, l in zip(axs, 'abc'): letter(a, l, -0.2)
fig.tight_layout(); fig.savefig('fig2_strength_distributions.png'); plt.close(fig); figs.append('fig2')
# Fig 3
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7)); v = np.sort(C_.v.values)
a.plot(v, np.arange(1, len(v) + 1) / len(v), color='#4C72B0', lw=1.5)
a.axvline(120, color='#6B6B6B', lw=.8, ls=':'); a.text(117, 0.75, f'120 MPa\n{100*(C_.v<120).mean():.0f}% below', fontsize=7, ha='right')
a.axvline(150, color='#6B6B6B', lw=.8, ls=':'); a.text(153, 0.30, f'150 MPa\n{100*(C_.v<150).mean():.0f}% below', fontsize=7, ha='left')
a.set_xlabel('Compressive strength (MPa)'); a.set_ylabel('Cumulative share of values'); a.set_title(f'{len(C_)} values, {C_.Paper_ID.nunique()} studies', loc='left')
mxs = mx.sort_values(); b.bar(np.arange(len(mxs)), mxs.values, color=np.where(mxs.values >= 150, '#4C72B0', np.where(mxs.values >= 120, '#8FA9D1', '#C44E52')), width=.9, lw=0)
for t in (120, 150): b.axhline(t, color='#6B6B6B', lw=.8, ls=':')
b.set_xlabel('Studies, ranked by their strongest mixture'); b.set_ylabel('Highest compressive\nstrength (MPa)'); b.set_xticks([])
b.set_title(f'{(mxs<150).sum()} of {len(mxs)} studies never reach 150 MPa', loc='left'); letter(a, 'a'); letter(b, 'b', -0.22)
fig.tight_layout(); fig.savefig('fig3_threshold.png'); plt.close(fig); figs.append('fig3')
# Fig 4
fig, ax = plt.subplots(figsize=(3.5, 2.8)); rg = np.random.default_rng(1)
for i, o in enumerate(order):
    v = C_[C_.cur == o].v.values; ax.scatter(i + rg.uniform(-.25, .25, len(v)), v, s=5, alpha=.35, color=col[o], marker=mk[o], lw=0)
    ax.plot([i - .3, i + .3], [np.median(v)] * 2, color='k', lw=2)
    ax.text(i, 285, f'n={len(v)}\n{C_[C_.cur==o].Paper_ID.nunique()} studies', ha='center', va='bottom', fontsize=7)
for t in (120, 150): ax.axhline(t, color='#6B6B6B', lw=.7, ls=':')
ax.set_xticks(range(len(order))); ax.set_xticklabels([o.replace('/', '/\n') for o in order]); ax.set_ylabel('Compressive strength (MPa)')
ax.set_ylim(0, 320); ax.set_title('Curing classes overlap across studies')
fig.tight_layout(); fig.savefig('fig4_compressive_by_curing.png'); plt.close(fig); figs.append('fig4')
# Fig 6
fig, ax = plt.subplots(figsize=(3.5, 2.8)); ax.scatter(e.fc, e.v, s=14, color='#4C72B0', alpha=.8, lw=0, label='Measured')
xx = np.linspace(e.fc.min() * .95, e.fc.max() * 1.05, 50)
for f_, lab, ls in [(lambda x: 3.84 * np.sqrt(x), 'Graybeal: 3.84√fc', '--'), (lambda x: 9.5 * x ** (1 / 3), 'AFGC: 9.5 fc^(1/3)', '-.'),
                    (lambda x: 21.5 * (x / 10) ** (1 / 3), 'fib: 21.5 (fc/10)^(1/3)', ':')]:
    ax.plot(xx, f_(xx), ls, color='#444444', lw=1, label=lab)
ax.set_xlabel('Compressive strength of same mixture (MPa)'); ax.set_ylabel('Elastic modulus (GPa)'); ax.legend(loc='lower right')
ax.margins(0.05); ax.set_title(f'Modulus vs strength ({len(e)} values, {e.Paper_ID.nunique()} studies)')
fig.tight_layout(); fig.savefig('fig6_modulus_vs_strength.png'); plt.close(fig); figs.append('fig6')
# Fig 7
cl = {'Flexural MOR / direct': ('#C44E52', 's', 'Flexural MOR'), 'Splitting / direct': ('#4C72B0', 'o', 'Splitting'), 'DEWS / direct': ('#55A868', '^', 'DEWS')}
fig, ax = plt.subplots(figsize=(3.5, 2.8)); xm, ym = 18, 45
for lv, (cc_, m_, lab) in cl.items():
    d = tm[tm.level == lv]; n_s = d.Paper_ID.nunique()
    ax.scatter(d.ref_val, d.val, s=16, color=cc_, marker=m_, alpha=.85, lw=0, label=f'{lab} ({len(d)} mixes, {n_s} {"study" if n_s==1 else "studies"})')
for k, ls in [(1, '--'), (2, ':'), (3, ':')]:
    ax.plot([0, xm], [0, k * xm], ls, color='#8C8C8C', lw=.8); xe = min(xm, ym / k) * 0.93
    ax.text(xe + 0.3, k * xe, f'{k}:1', fontsize=7, color='#6B6B6B', ha='left', va='center')
ax.set_xlim(0, xm); ax.set_ylim(0, ym); ax.set_xlabel('Direct tensile strength (MPa)'); ax.set_ylabel('Indirect tensile measure (MPa)')
ax.legend(loc='upper left'); ax.set_title('Indirect tests exceed direct tension')
fig.tight_layout(); fig.savefig('fig7_indirect_vs_direct.png'); plt.close(fig); figs.append('fig7')
# Fig 8
cc2 = {'DT': '#55A868', 'SP': '#4C72B0', 'F': '#C44E52'}; fig, ax = plt.subplots(figsize=(3.5, 2.8)); labs = []
for i, k in enumerate(['DT', 'SP', 'F']):
    r_ = rat[k][(rat[k] > 0) & (rat[k] < 0.6)]; st = late[(late.pc == k) & late.Mix_UID.isin(r_.index)].Paper_ID.nunique()
    ax.scatter(i + rg.uniform(-.25, .25, len(r_)), r_.values, s=7, alpha=.45, color=cc2[k], lw=0); ax.plot([i - .3, i + .3], [r_.median()] * 2, color='k', lw=2)
    ax.text(i + 0.33, r_.median(), f'{r_.median():.3f}', fontsize=7, va='center'); labs.append(f'{names[k]}\n{len(r_)} mixes\n{st} studies')
ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_ylabel('Ratio to compressive strength\nof the same mixture')
ax.set_ylim(0, 0.4); ax.set_xlim(-.5, 2.7); ax.set_title('Tensile measures normalised by strength')
fig.tight_layout(); fig.savefig('fig8_tensile_to_compressive.png'); plt.close(fig); figs.append('fig8')
# Fig 10
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8)); cvf = late[(late.pc == 'C') & late.Vf.notna()]
for o in order:
    d = cvf[cvf.cur == o]; a.scatter(d.Vf + rg.uniform(-.08, .08, len(d)), d.v, s=6, alpha=.4, color=col[o], marker=mk[o], lw=0, label=o)
a.set_xlabel('Fibre volume fraction (%)'); a.set_ylabel('Compressive strength (MPa)'); a.legend(loc='lower right')
a.set_title(f'(a) {len(cvf)} values, {cvf.Paper_ID.nunique()} studies', loc='left')
for k, m_, cc_ in [('DT', 'o', '#55A868'), ('F', 's', '#C44E52')]:
    d = late[(late.pc == k) & late.Vf.notna()]
    b.scatter(d.Vf + rg.uniform(-.08, .08, len(d)), d.v, s=8, alpha=.5, color=cc_, marker=m_, lw=0, label=f'{names[k]} ({len(d)} values, {d.Paper_ID.nunique()} studies)')
    gm_ = d.groupby(d.Vf.round(0)).v.median(); b.plot(gm_.index, gm_.values, '-', color=cc_, lw=1.5)
b.set_xlabel('Fibre volume fraction (%)'); b.set_ylabel('Strength (MPa)'); b.legend(loc='upper left'); b.set_title('(b) Fibre acts through the tensile test', loc='left')
fig.tight_layout(); fig.savefig('fig10_fibre_effects.png'); plt.close(fig); figs.append('fig10')
# Fig 13
cov = late.groupby('pc').agg(values=('v', 'size'), studies=('Paper_ID', 'nunique')).reindex(['C', 'F', 'DT', 'SP', 'E'])
fig, ax = plt.subplots(figsize=(3.5, 2.6)); yy = np.arange(len(cov))[::-1]; ax.barh(yy, cov.studies, color='#4C72B0', height=.6)
for y_, (n_, s_) in zip(yy, cov[['values', 'studies']].values): ax.text(s_ + 1, y_, f'{s_} studies, {n_} values', va='center', fontsize=7)
ax.set_yticks(yy); ax.set_yticklabels(['Compressive', 'Flexural', 'Direct tension', 'Splitting', 'Elastic modulus'])
ax.set_xlabel('Studies reporting the property'); ax.set_xlim(0, cov.studies.max() * 1.6); ax.set_title('Compression dominates the record')
fig.tight_layout(); fig.savefig('fig13_property_coverage.png'); plt.close(fig); figs.append('fig13')
# Carbon figure
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.2, 1]))
a = ax[0]; a.scatter(X.fc, X.ci, s=10, c='#4C72B0', alpha=.7, edgecolor='none')
a.set_xlabel('Compressive strength (MPa)'); a.set_ylabel('Material carbon intensity\n(kg CO$_2$-eq m$^{-3}$ MPa$^{-1}$)')
a.set_title('Material carbon intensity')
a.text(0.98, 0.95, f'n = {len(X)} mixes, {X.Paper_ID.nunique()} studies', transform=a.transAxes, ha='right', va='top', fontsize=7); a.margins(0.04)
b = ax[1]; labs = []; order_c = [o for o in ['Steam/hot >=80C', 'Oven/dry heat', 'Autoclave'] if o in s_base.index.get_level_values(0)]
for i, l in enumerate(order_c):
    v = s_base.loc[l].values
    b.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.12, .12, len(v)), v, s=14, c='#DD8452', alpha=.8, edgecolor='none')
    b.plot([i - .25, i + .25], [np.median(v)] * 2, c='k', lw=2)
    labs.append({'Steam/hot >=80C': 'Steam ≥80 °C', 'Oven/dry heat': 'Oven/dry heat', 'Autoclave': 'Autoclave'}[l] + f'\n({len(v)} studies)')
b.axhline(0, c='#6B6B6B', lw=.6); b.set_xticks(range(len(order_c))); b.set_xticklabels(labs)
b.set_ylabel('Change in kg CO$_2$ per MPa\nvs ambient (%)'); b.set_title('Heat curing, matched age ≥28 d (energy scaled by duration)'); b.margins(0.06)
letter(a, 'a'); letter(b, 'b', -0.25)
fig.tight_layout(); fig.savefig('fig_carbon_intensity.png'); plt.close(fig); figs.append('carbon')
note('\nFigures written:', ', '.join(figs))
step('Figures')
# ---------------------------------------------------------------- A. new Table 2
cu = E[E.family == 'Curing']; mt = cu[cu.matched.astype(bool)]
H80 = mt[(mt.level == 'Steam/hot >=80C') & (mt.pg == 'C')]
L = lambda lv, p: mt[(mt.level == lv) & (mt.pg == p)]
rows = [('Heat ≥80 °C, compressive', H80),
        ('Heat ≥80 °C, compressive, age not matched', cu[(~cu.matched.astype(bool)) & (cu.level == 'Steam/hot >=80C') & (cu.pg == 'C')]),
        ('Heat 40–79 °C, compressive', L('Steam/hot 40-79C', 'C')), ('Oven or dry heat, compressive', L('Oven/dry heat', 'C')),
        ('Autoclave, compressive', L('Autoclave', 'C')),
        ('Heat ≥80 °C, flexural', L('Steam/hot >=80C', 'F')),
        ('Heat ≥80 °C, direct tensile', L('Steam/hot >=80C', 'DT')), ('Heat ≥80 °C, splitting tensile', L('Steam/hot >=80C', 'SP')),
        ('Heat 40–79 °C, flexural', L('Steam/hot 40-79C', 'F')),
        ('Heat 40–79 °C, direct tensile', L('Steam/hot 40-79C', 'DT')), ('Heat 40–79 °C, splitting tensile', L('Steam/hot 40-79C', 'SP')),
        ('Autoclave, flexural (any age)', cu[(cu.level == 'Autoclave') & (cu.pg == 'F')]),
        ('Curing below 15 °C, compressive', L('Low temp <15C', 'C')), ('Curing below 15 °C, flexural', L('Low temp <15C', 'F')),
        ('Heat ≥80 °C, SF 0%', H80[H80.SF_pct_binder == 0]),
        ('Heat ≥80 °C, SF >0–15%', H80[(H80.SF_pct_binder > 0) & (H80.SF_pct_binder < 15)]),
        ('Heat ≥80 °C, SF ≥15%', H80[H80.SF_pct_binder >= 15]),
        ('Heat ≥80 °C, w/b ≤0.18', H80[H80.wb_allbinder <= 0.18]),
        ('Heat ≥80 °C, w/b >0.18–0.22', H80[(H80.wb_allbinder > 0.18) & (H80.wb_allbinder <= 0.22)]),
        ('Heat ≥80 °C, w/b >0.22', H80[H80.wb_allbinder > 0.22]),
        ('Heat ≥80 °C, reference <120 MPa', H80[H80.ref_val < 120]),
        ('Heat ≥80 °C, reference 120–150 MPa', H80[(H80.ref_val >= 120) & (H80.ref_val < 150)]),
        ('Heat ≥80 °C, reference ≥150 MPa', H80[H80.ref_val >= 150])]
tmd = E[E.family == 'Test method']
for lv, lab in [('Flexural MOR / direct', 'Flexural ÷ direct tension'), ('Splitting / direct', 'Splitting ÷ direct tension'),
                ('DEWS / direct', 'DEWS ÷ direct tension')]:
    rows.append((lab, tmd[tmd.level == lv]))
sp = E[(E.family == 'Specimen') & (E.pg == 'C')]
rows += [('Other cube sizes ÷ 100 mm cube', sp[sp['shape'].astype(str).str.contains('Cube')]),
         ('Cylinder ÷ 100 mm cube', sp[sp['shape'].astype(str).str.contains('Cylinder')]),
         ('Prism ÷ 100 mm cube or nearest', sp[sp['shape'].astype(str).str.contains('Prism')]),
         ('Sprayed ÷ cast', E[E.family == 'Placement'])]
T2all = pd.DataFrame([dict(row=l, **ml3(d)) for l, d in rows if len(d)])
T2all.round(3).to_csv('Table2_all_ages.csv', index=False)
note('\n[A1] TABLE 2, ALL AGES (sensitivity): three-level model (R; CI only k>=5, t(k-1); PI only k>=10)  +  old median-of-medians (MoM, 10,000 draws)')
note(T2all.round(2).to_string(index=False))
note('Overlap check: reference strata mixtures =', sum(len(d.Mix_UID.unique()) for l, d in rows if 'reference' in l),
     'vs H80 mixtures =', H80.Mix_UID.nunique(), '| mixtures in >1 reference stratum =',
     (H80.assign(st=pd.cut(H80.ref_val, [0, 120, 150, 999])).groupby('Mix_UID').st.nunique() > 1).sum())
step('New Table 2')

# ---------------------------------------------------------------- B. sensitivity of the headline (heat ≥80 °C, compressive)
g['stated'] = 1
def st(col): return g[col].notna() & ~g[col].astype(str).str.strip().str.upper().isin(['NR', 'NAN', '', 'NONE'])
nspec = st('n_specimens') | (st('n') if 'n' in g else False)
items = pd.DataFrame({'T': st('Curing_T_C'), 'dur': st('Curing_duration_h'), 'age': st('Test_age_d'), 'size': st('Dim1_mm'),
                      'std': st('Test_standard'), 'n': nspec, 'Paper_ID': g.Paper_ID})
score = (items.groupby('Paper_ID').mean() >= 0.8).sum(1)
note('\n[B] Reporting-completeness index: studies with score >=4 =', int((score >= 4).sum()), 'of', len(score))
sens = [('All (headline)', H80), ('Test age >= 28 d', H80[H80.agen >= 28]),
        ('Reference water/moist/standard only', H80[H80.ref_type == 'water']),
        ('Reference air/sealed/natural only', H80[H80.ref_type == 'air']),
        ('No figure-read values', H80[~H80.fig]), ('Completeness index >= 4', H80[H80.Paper_ID.map(score) >= 4]),
        ('Without study with most pairs', H80[H80.Paper_ID != H80.Paper_ID.value_counts().index[0]])]
for it_ in ['T', 'dur', 'age', 'size', 'std', 'n']:
    ok_ = items.groupby('Paper_ID')[it_].mean() >= 0.8
    sens.append((f'Only studies stating {it_}', H80[H80.Paper_ID.map(ok_).fillna(False)]))
SE_ = pd.DataFrame([dict(subset=l, **ml3(d)) for l, d in sens if len(d)])
SE_.round(3).to_csv('Sensitivity_headline.csv', index=False)
note(SE_[['subset', 'k', 'mixtures', 'pairs', 'R', 'lo', 'hi', 'MoM', 'study_range']].round(2).to_string(index=False))
note('Ref-type counts in H80 pairs:', H80.ref_type.value_counts().to_dict(), '| largest study:', H80.Paper_ID.value_counts().index[0],
     H80.Paper_ID.value_counts().iloc[0], 'pairs')
loo = []
for p in H80.Paper_ID.unique():
    o = ml3(H80[H80.Paper_ID != p]); loo.append(o.get('R', np.nan))
note('Leave-one-study-out R range:', round(np.nanmin(loo), 3), '-', round(np.nanmax(loo), 3))
step('Sensitivity of headline')

# ---------------------------------------------------------------- C. regression to the mean / coupling
X_ = H80.assign(lH=np.log(H80.val), lA=np.log(H80.ref_val))
X_['avg'] = (X_.lH + X_.lA) / 2
fa = smf.mixedlm('lnR ~ avg', X_, groups='Paper_ID').fit(reml=True)
fb = smf.mixedlm('lH ~ lA', X_, groups='Paper_ID').fit(reml=True)
zb = (fb.fe_params['lA'] - 1) / fb.bse_fe['lA']
note('\n[C] Oldham (lnR on mean of logs): slope', round(fa.fe_params['avg'], 3), 'SE', round(fa.bse_fe['avg'], 3),
     'p', round(fa.pvalues['avg'], 4))
note('    log H on log A: slope', round(fb.fe_params['lA'], 3), 'SE', round(fb.bse_fe['lA'], 3),
     '| test slope=1: z', round(zb, 2), 'p', round(2 * stats.norm.sf(abs(zb)), 4))
note('    naive lnR on log A slope (for reference):',
     round(smf.mixedlm('lnR ~ lA', X_, groups='Paper_ID').fit(reml=True).fe_params['lA'], 3))
step('Regression to the mean')

# ---------------------------------------------------------------- D. specimen size meta-regression
for shp in ['Cube', 'Cylinder']:
    d = sp[sp['shape'].astype(str).str.contains(shp)].copy(); d['ls'] = np.log(pd.to_numeric(d.dim, errors='coerce') / 100)
    d = d.dropna(subset=['ls'])
    if d.Paper_ID.nunique() >= 3:
        f = smf.mixedlm('lnR ~ ls', d, groups='Paper_ID').fit(reml=True)
        note(f'\n[D] {shp}: lnR ~ log(size/100): {len(d)} pairs, {d.Paper_ID.nunique()} studies | intercept',
             round(f.fe_params["Intercept"], 3), '| slope', round(f.fe_params['ls'], 3), 'SE', round(f.bse_fe['ls'], 3),
             'p', round(f.pvalues['ls'], 4), '| sizes', sorted(pd.to_numeric(d.dim, errors='coerce').dropna().unique().tolist()))
step('Specimen-size regression')

# ---------------------------------------------------------------- E. pair-level model: full table, robust SE, leave-one-out
H = E[(E.family == 'Curing') & (E.pg == 'C') & E.level.isin(heat) & E.wb_allbinder.notna() & E.SF_pct_binder.notna()].copy()
H['heat'] = pd.Categorical(H.level, categories=heat)
H['wbc'] = (H.wb_allbinder - H.wb_allbinder.median()) / 0.05; H['sfc'] = (H.SF_pct_binder - H.SF_pct_binder.median()) / 10
H['um'] = (~H.matched.astype(bool)).astype(int)
fml = 'lnR ~ heat + wbc + sfc + heat:sfc + um'
md = smf.mixedlm(fml, H, groups='Paper_ID', re_formula='1', vc_formula={'mix': '0+C(Mix_UID)'}).fit(reml=True)
ols = smf.ols(fml, H).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(H.Paper_ID)[0]})
k_ = H.Paper_ID.nunique(); tq = stats.t.ppf(.975, k_ - 1)
PT = pd.DataFrame({'MixedLM_coef': md.fe_params, 'MixedLM_SE': md.bse_fe, 'MixedLM_p': md.pvalues,
                   'ClusterOLS_coef': ols.params, 'ClusterOLS_SE': ols.bse})
PT['ClusterOLS_p_t(k-1)'] = 2 * stats.t.sf(np.abs(PT.ClusterOLS_coef / PT.ClusterOLS_SE), k_ - 1)
loo = {c_: [] for c_ in PT.index}
for p in H.Paper_ID.unique():
    try:
        fp = smf.mixedlm(fml, H[H.Paper_ID != p], groups='Paper_ID', re_formula='1', vc_formula={'mix': '0+C(Mix_UID)'}).fit(reml=True).fe_params
        for c_ in loo: loo[c_].append(fp.get(c_, np.nan))
    except Exception: pass
PT['LOO_min'] = [np.nanmin(loo[c_]) for c_ in PT.index]; PT['LOO_max'] = [np.nanmax(loo[c_]) for c_ in PT.index]
PT.round(4).to_csv('Pair_model_full_table.csv')
note(f'\n[E] PAIR-LEVEL MODEL: {len(H)} pairs, {k_} studies, {H.Mix_UID.nunique()} mixtures; study SD',
     round(np.sqrt(float(md.cov_re.iloc[0, 0])), 3), '| mixture var', round(float(np.atleast_1d(md.vcomp)[0]), 4), '| resid', round(md.scale, 4))
note(PT.round(3).to_string())
note('Pairs per study (top 3):', H.Paper_ID.value_counts().head(3).to_dict())
step('Pair-level model')

# ---------------------------------------------------------------- F. log-strength models: full tables, robust SE, LOO
D = g[g.Property.str.contains('Compress') & (g.family == 'Curing')].copy()
D['age'] = pd.to_numeric(D.Test_age_d, errors='coerce')
for col in ['wb_allbinder', 'SF_pct_binder', 'Fibre_Vf_pct']: D[col] = pd.to_numeric(D.Mix_UID.map(mm[col]), errors='coerce')
D['lv'] = D.apply(curlevel, axis=1); D['heat'] = D.lv.isin(heat).astype(int); D['cold'] = (D.lv == 'Low temp <15C').astype(int)
D = D.dropna(subset=['age', 'wb_allbinder', 'SF_pct_binder', 'Fibre_Vf_pct']); D = D[D.age > 0]
D['y'] = np.log(D.Value); D['la'] = np.log(D.age); D['wb'] = (D.wb_allbinder - 0.20) / 0.05
D['sf'] = (D.SF_pct_binder - 15) / 10; D['vf'] = D.Fibre_Vf_pct; D = D.rename(columns={'Mix_UID': 'mix'})
FIT = lambda f_, d: smf.mixedlm(f_, d, groups='Paper_ID', re_formula='1', vc_formula={'mixv': '0+C(mix)'}).fit(reml=False)
mods = {'M1 log age': 'y~la', 'M2 + composition': 'y~la+wb+sf+vf', 'M3 + route': 'y~la+heat+cold',
        'M4 composition + route': 'y~la+wb+sf+vf+heat+cold', 'M5 + heat×SF': 'y~la+wb+sf+vf+heat+cold+heat:sf'}
allc = []
for k, f_ in mods.items():
    r5 = FIT(f_, D)
    allc.append(pd.DataFrame({'model': k, 'coef': r5.fe_params, 'SE': r5.bse_fe, 'p': r5.pvalues}).iloc[:len(r5.fe_params)])
FC = pd.concat(allc); FC.round(4).to_csv('Strength_models_all_coefficients.csv')
o5 = smf.ols(mods['M5 + heat×SF'], D).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(D.Paper_ID)[0]})
kD = D.Paper_ID.nunique()
note(f'\n[F] LOG-STRENGTH MODELS: {len(D)} values, {kD} studies, {D.mix.nunique()} mixtures')
note('Rows per study (top 3):', D.Paper_ID.value_counts().head(3).to_dict())
note(FC.round(3).to_string())
note('M5 cluster-robust OLS (t, k-1 df):')
note(pd.DataFrame({'coef': o5.params, 'SE': o5.bse, 'p': 2 * stats.t.sf(np.abs(o5.params / o5.bse), kD - 1)}).round(3).to_string())
lo5 = []
for p in D.Paper_ID.unique():
    try: lo5.append(FIT(mods['M5 + heat×SF'], D[D.Paper_ID != p]).fe_params[['heat', 'sf', 'heat:sf']].values)
    except Exception: pass
lo5 = np.array(lo5)
note('M5 leave-one-study-out ranges: heat', np.round(lo5[:, 0].min(), 3), '-', np.round(lo5[:, 0].max(), 3),
     '| sf', np.round(lo5[:, 1].min(), 3), '-', np.round(lo5[:, 1].max(), 3),
     '| heat:sf', np.round(lo5[:, 2].min(), 3), '-', np.round(lo5[:, 2].max(), 3))
r5 = FIT(mods['M5 + heat×SF'], D[D.Paper_ID != D.Paper_ID.value_counts().index[0]])
note('M5 without largest study: heat', round(r5.fe_params['heat'], 3), '| sf', round(r5.fe_params['sf'], 3),
     '| heat:sf', round(r5.fe_params['heat:sf'], 3), 'p', round(r5.pvalues['heat:sf'], 4))
step('Strength models')

# ---------------------------------------------------------------- G. dose-response, within vs between study
DR = mt[(mt.pg == 'C') & mt.level.isin(['Steam/hot >=80C', 'Steam/hot 40-79C'])].copy()
DR['T'] = pd.to_numeric(DR['T'], errors='coerce'); DR['dur'] = pd.to_numeric(DR['dur'], errors='coerce')
DR = DR.dropna(subset=['T', 'dur']); DR = DR[DR.dur > 0]
DR['Tc'] = (DR['T'] - 90) / 10; DR['ld'] = np.log2(DR.dur / 48); DR['lref'] = np.log(DR.ref_val / 130)
for v_ in ['Tc', 'ld']:
    DR[v_ + '_b'] = DR.groupby('Paper_ID')[v_].transform('mean'); DR[v_ + '_w'] = DR[v_] - DR[v_ + '_b']
fd = smf.mixedlm('lnR ~ Tc_w + Tc_b + ld_w + ld_b + lref', DR, groups='Paper_ID').fit(reml=True)
ci = fd.conf_int()
note(f'\n[G] DOSE-RESPONSE: {len(DR)} pairs, {DR.Paper_ID.nunique()} studies; T range {DR["T"].min():g}-{DR["T"].max():g} °C,'
     f' duration {DR.dur.min():g}-{DR.dur.max():g} h; studies with >1 temperature: {(DR.groupby("Paper_ID")["T"].nunique()>1).sum()},'
     f' with >1 duration: {(DR.groupby("Paper_ID").dur.nunique()>1).sum()}')
note(pd.DataFrame({'coef': fd.fe_params, 'lo': ci[0], 'hi': ci[1], 'p': fd.pvalues}).iloc[:6].round(3).to_string())
note('corr(T, log duration) across pairs:', round(np.corrcoef(DR.Tc, DR.ld)[0, 1], 2))
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7))
a.scatter(DR['T'] + np.random.default_rng(2).uniform(-1, 1, len(DR)), np.exp(DR.lnR), s=8, alpha=.5, color='#C44E52', lw=0); a.axhline(1, color='#6B6B6B', lw=.7)
a.set_xlabel('Curing temperature (°C)'); a.set_ylabel('Strength ratio, heat ÷ ambient twin'); a.set_title('(a) Temperature', loc='left')
b.scatter(DR.dur * np.exp(np.random.default_rng(3).uniform(-.05, .05, len(DR))), np.exp(DR.lnR), s=8, alpha=.5, color='#C44E52', lw=0); b.set_xscale('log'); b.set_xticks([8, 12, 24, 48, 72]); b.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); b.minorticks_off(); b.axhline(1, color='#6B6B6B', lw=.7)
b.set_xlabel('Curing duration (h, log scale)'); b.set_title('(b) Duration', loc='left')
fig.tight_layout(); fig.savefig('figS_dose_response.png'); plt.close(fig)
step('Dose-response')

# ---------------------------------------------------------------- H. factorial: 28 d only + crossed variance components
gg = g[(g.family == 'Curing') & g.Property.str.contains('Compress')].copy()
gg['lv'] = gg.Curing_type.astype(str) + '|' + gg.Curing_T_C.astype(str) + '|' + gg.Curing_duration_h.astype(str)
gg['y'] = np.log(gg.Value); gg['a'] = pd.to_numeric(gg.Test_age_d, errors='coerce'); fac = []; cells = []
for (pid, age), d in gg[gg.a == 28].groupby(['Paper_ID', 'a']):
    cell = d.groupby(['Mix_UID', 'lv']).y.mean().unstack().dropna(axis=1, thresh=2).dropna()
    if cell.shape[0] >= 2 and cell.shape[1] >= 2:
        gm = cell.values.mean(); a_ = cell.mean(1) - gm; b_ = cell.mean(0) - gm
        ssm = cell.shape[1] * (a_**2).sum(); ssc = cell.shape[0] * (b_**2).sum(); tot = ((cell.values - gm)**2).sum()
        fac.append(dict(Paper_ID=pid, design=f'{cell.shape[0]} x {cell.shape[1]}', mix=100*ssm/tot, cur=100*ssc/tot, inter=100*(tot-ssm-ssc)/tot))
        cc_ = cell.stack().rename('y').reset_index(); cc_['Paper_ID'] = pid; cells.append(cc_)
F28 = pd.DataFrame(fac); F28.round(1).to_csv('Factorial_28d.csv', index=False)
note(f'\n[H] FACTORIAL at 28 d only: {len(F28)} studies (sums of squares from balanced two-way cell means, one mean per cell)')
note(F28.round(0).to_string(index=False))
note('Medians  mixture', round(F28.mix.median()), '| curing', round(F28.cur.median()), '| mixture×curing', round(F28.inter.median()))
CC = pd.concat(cells); CC['one'] = 1; CC['cl'] = CC.Paper_ID + '|' + CC.lv; CC['mc'] = CC.Mix_UID + '|' + CC.lv
step('Factorial 28 d')


# =====================================================================  PHASE 1, PART 2
def coef_table(fit):                                  # full fixed-effect table (fixes the Part-1 index bug)
    ix = fit.fe_params.index; ci = fit.conf_int().loc[ix]
    return pd.DataFrame({'coef': fit.fe_params, 'SE': fit.bse_fe.loc[ix], 'lo': ci[0], 'hi': ci[1], 'p': fit.pvalues.loc[ix]})

# ---------------------------------------------------------------- A. Table 2, main = test age >= 28 d
cu = E[E.family == 'Curing']; mt = cu[cu.matched.astype(bool)]; m28 = mt[mt.agen >= 28]
def rows_for(M_):
    H = M_[(M_.level == 'Steam/hot >=80C') & (M_.pg == 'C')]
    L = lambda lv, p: M_[(M_.level == lv) & (M_.pg == p)]
    return [('Heat ≥80 °C, compressive', H), ('Heat 40–79 °C, compressive', L('Steam/hot 40-79C', 'C')),
            ('Oven or dry heat, compressive', L('Oven/dry heat', 'C')), ('Autoclave, compressive', L('Autoclave', 'C')),
            ('Heat ≥80 °C, flexural', L('Steam/hot >=80C', 'F')), ('Heat ≥80 °C, direct tensile', L('Steam/hot >=80C', 'DT')),
            ('Heat ≥80 °C, splitting tensile', L('Steam/hot >=80C', 'SP')), ('Heat 40–79 °C, flexural', L('Steam/hot 40-79C', 'F')),
            ('Heat 40–79 °C, splitting tensile', L('Steam/hot 40-79C', 'SP')), ('Autoclave, flexural', L('Autoclave', 'F')),
            ('Curing below 15 °C, compressive', L('Low temp <15C', 'C')), ('Curing below 15 °C, flexural', L('Low temp <15C', 'F')),
            ('Heat ≥80 °C, SF 0%', H[H.SF_pct_binder == 0]),
            ('Heat ≥80 °C, SF >0–15%', H[(H.SF_pct_binder > 0) & (H.SF_pct_binder < 15)]), ('Heat ≥80 °C, SF ≥15%', H[H.SF_pct_binder >= 15]),
            ('Heat ≥80 °C, w/b ≤0.18', H[H.wb_allbinder <= 0.18]),
            ('Heat ≥80 °C, w/b >0.18–0.22', H[(H.wb_allbinder > 0.18) & (H.wb_allbinder <= 0.22)]), ('Heat ≥80 °C, w/b >0.22', H[H.wb_allbinder > 0.22]),
            ('Heat ≥80 °C, reference <120 MPa', H[H.ref_val < 120]),
            ('Heat ≥80 °C, reference 120–150 MPa', H[(H.ref_val >= 120) & (H.ref_val < 150)]), ('Heat ≥80 °C, reference ≥150 MPa', H[H.ref_val >= 150])]
T28 = pd.DataFrame([dict(row=l, **ml3(d)) for l, d in rows_for(m28) if len(d)])
TAL = pd.DataFrame([dict(row=l, **ml3(d)) for l, d in rows_for(mt) if len(d)])
T2 = T28.merge(TAL[['row', 'k', 'R', 'lo', 'hi']].rename(columns=lambda c_: c_ if c_ == 'row' else c_ + '_allages'), on='row', how='outer')
T2.round(3).to_csv('Table2_main_28d.csv', index=False)
note('[A] TABLE 2 MAIN (age-matched, test age >= 28 d) with all-ages columns; CI k>=5, PI k>=10')
note(T2[['row', 'k', 'mixtures', 'pairs', 'R', 'lo', 'hi', 'PI_lo', 'PI_hi', 'study_range', 'k_allages', 'R_allages', 'lo_allages', 'hi_allages']].round(2).to_string(index=False))
H28 = m28[(m28.level == 'Steam/hot >=80C') & (m28.pg == 'C')]
note('Mixtures in >1 reference stratum (28 d):', (H28.assign(s=pd.cut(H28.ref_val, [0, 120, 150, 999])).groupby('Mix_UID').s.nunique() > 1).sum())
lo_ = [ml3(H28[H28.Paper_ID != p]).get('R', np.nan) for p in H28.Paper_ID.unique()]
note('Headline 28 d leave-one-study-out range:', round(np.nanmin(lo_), 3), '-', round(np.nanmax(lo_), 3),
     '| water/moist ref only:', round(ml3(H28[H28.ref_type == 'water']).get('R', np.nan), 3),
     '| no figure-read:', round(ml3(H28[~H28.fig]).get('R', np.nan), 3), 'k', H28[~H28.fig].Paper_ID.nunique())
X_ = H28.assign(lH=np.log(H28.val), lA=np.log(H28.ref_val)); X_['avg'] = (X_.lH + X_.lA) / 2
fa = smf.mixedlm('lnR ~ avg', X_, groups='Paper_ID').fit(reml=True)
note('Oldham (28 d): slope', round(fa.fe_params['avg'], 3), 'SE', round(fa.bse_fe['avg'], 3), 'p', round(fa.pvalues['avg'], 4))
step('Table 2 main')

# ---------------------------------------------------------------- B. full coefficient tables (both models)
Hm = E[(E.family == 'Curing') & (E.pg == 'C') & E.level.isin(heat) & E.wb_allbinder.notna() & E.SF_pct_binder.notna()].copy()
Hm['heat'] = pd.Categorical(Hm.level, categories=heat)
Hm['wbc'] = (Hm.wb_allbinder - Hm.wb_allbinder.median()) / 0.05; Hm['sfc'] = (Hm.SF_pct_binder - Hm.SF_pct_binder.median()) / 10
Hm['um'] = (~Hm.matched.astype(bool)).astype(int)
fp = smf.mixedlm('lnR ~ heat + wbc + sfc + heat:sfc + um', Hm, groups='Paper_ID', re_formula='1',
                 vc_formula={'mix': '0+C(Mix_UID)'}).fit(reml=True)
coef_table(fp).round(4).to_csv('TableS2a_pair_model_coefficients.csv')
note('\n[B] Pair model centring: w/b median', round(Hm.wb_allbinder.median(), 3), '| SF median', round(Hm.SF_pct_binder.median(), 1))
D = g[g.Property.str.contains('Compress') & (g.family == 'Curing')].copy()
D['age'] = pd.to_numeric(D.Test_age_d, errors='coerce')
for col in ['wb_allbinder', 'SF_pct_binder', 'Fibre_Vf_pct']: D[col] = pd.to_numeric(D.Mix_UID.map(mm[col]), errors='coerce')
D['lv'] = D.apply(curlevel, axis=1); D['heat'] = D.lv.isin(heat).astype(int); D['cold'] = (D.lv == 'Low temp <15C').astype(int)
D = D.dropna(subset=['age', 'wb_allbinder', 'SF_pct_binder', 'Fibre_Vf_pct']); D = D[D.age > 0]
D['y'] = np.log(D.Value); D['la'] = np.log(D.age); D['wb'] = (D.wb_allbinder - 0.20) / 0.05
D['sf'] = (D.SF_pct_binder - 15) / 10; D['vf'] = D.Fibre_Vf_pct; D = D.rename(columns={'Mix_UID': 'mix'})
mods = {'M1': 'y~la', 'M2': 'y~la+wb+sf+vf', 'M3': 'y~la+heat+cold', 'M4': 'y~la+wb+sf+vf+heat+cold', 'M5': 'y~la+wb+sf+vf+heat+cold+heat:sf'}
allc = []
for k_, f_ in mods.items():
    r_ = smf.mixedlm(f_, D, groups='Paper_ID', re_formula='1', vc_formula={'mixv': '0+C(mix)'}).fit(reml=False)
    t_ = coef_table(r_); t_.insert(0, 'model', k_); allc.append(t_)
FC = pd.concat(allc); FC.round(4).to_csv('TableS2b_strength_model_coefficients.csv')
note('[B] Strength models, all fixed effects:'); note(FC.round(3).to_string())
note('Selection of the 929 rows: curing contrasts with compressive values and complete w/b, SF and fibre data;',
     'studies', D.Paper_ID.nunique(), 'of', g[g.Property.str.contains('Compress')].Paper_ID.nunique(), 'compressive contrast studies;',
     'w/b range', round(D.wb_allbinder.min(), 3), '-', round(D.wb_allbinder.max(), 3), '| mixtures with w/b > 0.22:',
     D[D.wb_allbinder > 0.22].mix.nunique())
step('Coefficient tables')

# ---------------------------------------------------------------- C. factorial, pooled SS + 200 °C check
gg = g[(g.family == 'Curing') & g.Property.str.contains('Compress')].copy()
gg['lv'] = gg.Curing_type.astype(str) + '|' + gg.Curing_T_C.astype(str) + '|' + gg.Curing_duration_h.astype(str)
gg['y'] = np.log(gg.Value); gg['a'] = pd.to_numeric(gg.Test_age_d, errors='coerce'); sm_ = np.zeros(3)
for (pid, age), d in gg[gg.a == 28].groupby(['Paper_ID', 'a']):
    cell = d.groupby(['Mix_UID', 'lv']).y.mean().unstack().dropna(axis=1, thresh=2).dropna()
    if cell.shape[0] >= 2 and cell.shape[1] >= 2:
        gm = cell.values.mean(); ssm = cell.shape[1] * ((cell.mean(1) - gm)**2).sum(); ssc = cell.shape[0] * ((cell.mean(0) - gm)**2).sum()
        tot = ((cell.values - gm)**2).sum(); sm_ += [ssm, ssc, tot - ssm - ssc]
note('\n[C] Factorial 28 d, pooled sums of squares over the designs: mixture', round(100 * sm_[0] / sm_.sum()),
     '% | curing', round(100 * sm_[1] / sm_.sum()), '% | mixture×curing', round(100 * sm_[2] / sm_.sum()), '%')
DR = mt[(mt.pg == 'C') & mt.level.isin(['Steam/hot >=80C', 'Steam/hot 40-79C'])].copy()
DR['T'] = pd.to_numeric(DR['T'], errors='coerce')
hot = DR[DR['T'] > 100]
note('[C] Steam/hot pairs above 100 °C:', len(hot), 'pairs |',
     hot.groupby('Paper_ID').agg(T=('T', lambda s: sorted(s.unique().tolist())), n=('lnR', 'size')).to_dict('index'))
ct_ = g[g.Paper_ID.isin(hot.Paper_ID.unique()) & (pd.to_numeric(g.Curing_T_C, errors='coerce') > 100)].Curing_type.value_counts().head(8).to_dict()
note('    their curing_type labels:', ct_)
step('Factorial + 200 C check')

# ---------------------------------------------------------------- D. counts + Table S3 rebuilt from the pairs
E['search'] = E.Paper_ID.str[0].map({'W': 'Search 1', 'R': 'Core set', 'G': 'Search 3'})
S3 = E.groupby('Paper_ID').agg(search=('search', 'first'), mixtures=('Mix_UID', 'nunique'), pairs=('lnR', 'size'),
                               matched=('matched', lambda s: int(s.astype(bool).sum())),
                               families=('family', lambda s: ', '.join(sorted(s.unique())))).reset_index()
S3['unmatched'] = S3.pairs - S3.matched
tot = pd.DataFrame([dict(Paper_ID='TOTAL', search='', mixtures=E.Mix_UID.nunique(), pairs=len(E), matched=S3.matched.sum(),
                         unmatched=S3.unmatched.sum(), families='')])
pd.concat([S3, tot]).to_csv('TableS3_rebuilt.csv', index=False)
note('\n[D] Table S3 rebuilt: studies', len(S3), '| mixtures', E.Mix_UID.nunique(), '| pairs', len(E),
     '| age-matched', S3.matched.sum(), '| unmatched', S3.unmatched.sum())
note('Studies per search:', S3.search.value_counts().to_dict(), '| sum of per-study mixtures', S3.mixtures.sum(),
     '(mixtures shared across contrasts counted once in total)')
note('Pairs by family and matched:', E.groupby(['family', E.matched.astype(bool)]).size().to_dict())
note('Contrast studies with zero pairs (in Contrast_groups but not in pairs):',
     sorted(set(c.Paper_ID.unique()) - set(E.Paper_ID.unique())))
H_ = mt[mt.level.isin(heat) & (mt.pg == 'C')]
for lab, d in [('Heat >=80 C, matched, all ages', mt[(mt.level == 'Steam/hot >=80C') & (mt.pg == 'C')]),
               ('Any heat route, matched, all ages', H_), ('Any heat route, matched, >=28 d', H_[H_.agen >= 28]),
               ('Any heat route, all pairs', cu[cu.level.isin(heat) & (cu.pg == 'C')])]:
    sub = d[d.ref_val < 150]; up = sub[sub.val >= 150]
    note(f'Crossing 150 MPa [{lab}]: {up.Mix_UID.nunique()} of {sub.Mix_UID.nunique()} sub-150 mixtures '
         f'({up.Paper_ID.nunique()} of {sub.Paper_ID.nunique()} studies)')
step('Counts + Table S3')

# ---------------------------------------------------------------- E. carbon, energy scaled by duration
M = m.copy()
f = lambda c_: pd.to_numeric(M[c_], errors='coerce').fillna(0) if c_ in M else 0
EF = {'Cement_kg': 0.82, 'SF_kg': 0.02, 'FlyAsh_kg': 0.008, 'FA_kg': 0.008, 'Slag_kg': 0.083, 'MK_kg': 0.33, 'Sand_kg': 0.0025,
      'QuartzPowder_kg': 0.023, 'Quartz_kg': 0.023, 'LimestonePowder_kg': 0.01, 'SP_kg': 0.72, 'Fibre_kg': 1.49}
pd.DataFrame({'factor_kgCO2_per_kg': EF, 'status': {k_: ('assumed' if k_ in ['Slag_kg', 'MK_kg', 'QuartzPowder_kg', 'Quartz_kg',
              'LimestonePowder_kg'] else 'from cited source') for k_ in EF}}).to_csv('Emission_factors.csv')
fk = f('Fibre_kg'); M['Fibre_kg_eff'] = np.where(fk > 0, fk, pd.to_numeric(M.Fibre_Vf_pct, errors='coerce').fillna(0) * 78.5)
M['co2'] = sum((M['Fibre_kg_eff'] if k_ == 'Fibre_kg' else f(k_)) * v for k_, v in EF.items())
M.loc[~(f('Cement_kg') > 0), 'co2'] = np.nan
Hp = E[(E.family == 'Curing') & E.level.isin(heat) & (E.pg == 'C') & E.matched.astype(bool) & (E.agen >= 28)]
Hp = Hp.merge(M[['Mix_UID', 'co2']], on='Mix_UID').dropna(subset=['co2']).copy()
Hp['dur_h'] = pd.to_numeric(Hp.dur, errors='coerce')
Hp['cur_kg'] = 49.27 * Hp.dur_h.fillna(72).clip(upper=72 * 3) / 72 * 0.521          # 49.27 kWh per 72 h steam cycle [89], 0.521 kg/kWh
Hp['chg_fixed'] = 100 * (((Hp.co2 + 25.7) / Hp.val) / (Hp.co2 / Hp.ref_val) - 1)
Hp['chg_scaled'] = 100 * (((Hp.co2 + Hp.cur_kg) / Hp.val) / (Hp.co2 / Hp.ref_val) - 1)
Hp['breakeven_pct'] = 100 * Hp.cur_kg / Hp.co2
out_c = []
for lv_, d in Hp.groupby('level'):
    s1 = d.groupby('Paper_ID').chg_fixed.median(); s2 = d.groupby('Paper_ID').chg_scaled.median()
    out_c.append(dict(route=lv_, studies=len(s1), mixtures=d.Mix_UID.nunique(), dur_h_range=f'{d.dur_h.min():g}-{d.dur_h.max():g}',
                      dur_missing=int(d.dur_h.isna().sum()), chg_fixed_25_7=s1.median(), worse_fixed=(s1 > 0).sum(),
                      chg_duration_scaled=s2.median(), worse_scaled=(s2 > 0).sum(), breakeven_gain_pct=d.breakeven_pct.median(),
                      material_co2_median=d.co2.median(), illustrative=lv_ in ['Oven/dry heat', 'Autoclave']))
CT = pd.DataFrame(out_c); CT.round(1).to_csv('Carbon_tradeoff.csv', index=False)
note('\n[E] CARBON (age-matched, >=28 d): change in kg CO2 per MPa vs the ambient twin; fixed 25.7 vs duration-scaled energy')
note(CT.round(1).to_string(index=False))
note('Material CO2 of these mixes: median', round(Hp.co2.median()), 'range', round(Hp.co2.min()), '-', round(Hp.co2.max()), 'kg/m3')
step('Carbon')

# ---------------------------------------------------------------- F. descriptive by specimen type
Al = CV.copy(); Al['v'] = pd.to_numeric(Al.v, errors='coerce'); Al['age'] = pd.to_numeric(Al.age, errors='coerce')
C_ = Al[((Al.age >= 28) | Al.age.isna()) & (Al.pc == 'C')].copy()
C_['shape'] = C_.Specimen_shape.astype(str).str.extract(r'(Cube|Cylinder|Prism)', expand=False).fillna('Other/NR')
dsc = C_.groupby('shape').agg(values=('v', 'size'), studies=('Paper_ID', 'nunique'), median=('v', 'median'),
                              below150_pct=('v', lambda s: 100 * (s < 150).mean()))
dsc['study_weighted_median'] = C_.groupby(['shape', 'Paper_ID']).v.median().groupby(level=0).median()
dsc.round(1).to_csv('Descriptive_by_specimen.csv')
note('\n[F] Compressive values (>=28 d or age NR) by specimen type:'); note(dsc.round(1).to_string())
step('Descriptive by specimen')



# ---------------------------------------------------------------- Fig. 5: route effects (main Table 2, test age >= 28 d)
F5 = T2[T2.row.isin(['Heat ≥80 °C, compressive', 'Heat 40–79 °C, compressive', 'Oven or dry heat, compressive',
                     'Autoclave, compressive', 'Heat ≥80 °C, flexural', 'Curing below 15 °C, compressive',
                     'Curing below 15 °C, flexural'])].copy()
lab5 = {'Heat ≥80 °C, compressive': 'Steam/hot ≥80 °C, compressive', 'Heat 40–79 °C, compressive': 'Steam/hot 40–79 °C, compressive',
        'Oven or dry heat, compressive': 'Oven/dry heat, compressive', 'Autoclave, compressive': 'Autoclave, compressive',
        'Heat ≥80 °C, flexural': 'Steam/hot ≥80 °C, flexural', 'Curing below 15 °C, compressive': 'Below 15 °C, compressive',
        'Curing below 15 °C, flexural': 'Below 15 °C, flexural'}
F5['order'] = F5.row.map({k_: i for i, k_ in enumerate(lab5)}); F5 = F5.sort_values('order', ascending=False).reset_index(drop=True)
TM = TAL_tm = pd.DataFrame([dict(row=l, **ml3(d)) for l, d in
        [('Flexural ÷ direct tension', E[(E.family == 'Test method') & (E.level == 'Flexural MOR / direct')]),
         ('Other cube sizes ÷ 100 mm cube', E[(E.family == 'Specimen') & (E.pg == 'C') & E['shape'].astype(str).str.contains('Cube')]),
         ('Cylinder ÷ 100 mm cube', E[(E.family == 'Specimen') & (E.pg == 'C') & E['shape'].astype(str).str.contains('Cylinder')])]])
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=1.25))
for ax_, D5, labels in [(a, F5, [lab5[r_] for r_ in F5.row]), (b, TM.iloc[::-1].reset_index(drop=True), list(TM.row[::-1]))]:
    for i, r_ in D5.iterrows():
        lo_r, hi_r = [float(x) for x in r_.study_range.split('-')]
        ax_.plot([lo_r, hi_r], [i, i], color='#BBBBBB', lw=4, solid_capstyle='butt', zorder=1)
        if pd.notna(r_.get('lo')): ax_.plot([r_.lo, r_.hi], [i, i], color='k', lw=1.2, zorder=2)
        est = r_.R if pd.notna(r_.R) else r_.MoM
        ax_.plot(est, i, 'o' if pd.notna(r_.get('lo')) else 'D', ms=5, mfc='#C44E52' if pd.notna(r_.get('lo')) else 'white',
                 mec='#C44E52', zorder=3)
    ax_.axvline(1, color='#6B6B6B', lw=.7); ax_.set_yticks(range(len(D5))); ax_.set_yticklabels([f'{l_} (k = {int(k_)})' for l_, k_ in zip(labels, D5.k)])
    ax_.set_xscale('log'); ax_.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_.set_ylim(-0.6, len(D5) - 0.4)
a.set_xticks([0.6, 0.8, 1, 1.2, 1.5, 2]); a.set_xlabel('Ratio to ambient twin (log scale)')
a.set_title('(a) Curing route, age-matched, test age ≥28 d', loc='left')
b.set_xlim(0.75, 6); b.set_xticks([1, 2, 3, 5]); b.set_xlabel('Ratio to reference (log scale)'); b.set_title('(b) Test method, specimen', loc='left')
fig.savefig('fig5_route_effects.png'); plt.close(fig)
note('\nFig. 5 written: filled circle + black line = three-level estimate with 95% CI (k >= 5); open diamond = median of study medians (k < 5); grey bar = range of study medians')
step('Fig. 5 forest')

# =====================================================================  ROUND 2: dependence checks, prediction intervals, heat-factor CIs
def fit3(d, extra=None):
    vc = {'mix': '0+C(Mix_UID)'}
    if extra: vc[extra] = f'0+C({extra})'
    return smf.mixedlm('lnR ~ 1', d, groups='Paper_ID', re_formula='1', vc_formula=vc).fit(reml=True)
def fit2(d):
    return smf.mixedlm('lnR ~ 1', d, groups='Paper_ID', re_formula='1').fit(reml=True)
def summ(f, k, label, n):
    b, se = f.fe_params.iloc[0], f.bse_fe.iloc[0]; t2 = float(f.cov_re.iloc[0, 0])
    vc = dict(zip(f.model.exog_vc.names, np.atleast_1d(f.vcomp))) if len(np.atleast_1d(f.vcomp)) else {}
    other = sum(vc.values()); tq = stats.t.ppf(.975, k - 1)
    return dict(analysis=label, k=k, n=n, R=np.exp(b), lo=np.exp(b - tq * se), hi=np.exp(b + tq * se),
                PI_newstudy_lo=np.exp(b - tq * np.sqrt(se**2 + t2)), PI_newstudy_hi=np.exp(b + tq * np.sqrt(se**2 + t2)),
                PI_newmix_lo=np.exp(b - tq * np.sqrt(se**2 + t2 + other)), PI_newmix_hi=np.exp(b + tq * np.sqrt(se**2 + t2 + other)),
                tau_study=np.sqrt(t2), **{f'var_{k_}': v for k_, v in vc.items()}, resid_var=f.scale)

cu = E[E.family == 'Curing']; H = cu[cu.matched.astype(bool) & (cu.agen >= 28) & (cu.level == 'Steam/hot >=80C') & (cu.pg == 'C')].copy()
H['refid'] = H.Paper_ID + '|' + H.grp.astype(str) + '|' + H.Property + '|' + H.ref_age.astype(str) + '|' + H.ref_val.round(3).astype(str)
k = H.Paper_ID.nunique()
note('[R1] Headline (heat >=80 C, compressive, age-matched, >=28 d):', len(H), 'pairs,', H.Mix_UID.nunique(), 'mixtures,', H.refid.nunique(),
     'distinct reference values,', k, 'studies; pairs per reference: max', H.refid.value_counts().max(), ', share of pairs sharing a reference',
     round((H.refid.map(H.refid.value_counts()) > 1).mean(), 2))
rows = [summ(fit3(H), k, 'A. Three-level (pairs in mixtures in studies) - headline', len(H)),
        summ(fit3(H, 'refid'), k, 'B. Four-level: + shared-reference random effect', len(H))]
Href = H.groupby(['Paper_ID', 'Mix_UID', 'refid'], as_index=False).lnR.mean()
rows.append(summ(fit3(Href), k, 'C. One value per shared reference (pairs averaged), three-level', len(Href)))
Hmix = H.groupby(['Paper_ID', 'Mix_UID'], as_index=False).lnR.mean()
rows.append(summ(fit2(Hmix), k, 'D. One value per mixture, two-level (study)', len(Hmix)))
Hst = H.groupby('Paper_ID').lnR.mean()
tq = stats.t.ppf(.975, k - 1); m_, s_ = Hst.mean(), Hst.std(ddof=1) / np.sqrt(k)
rows.append(dict(analysis='E. One value per study, t-interval of study means', k=k, n=k, R=np.exp(m_), lo=np.exp(m_ - tq * s_), hi=np.exp(m_ + tq * s_)))
DEP = pd.DataFrame(rows); DEP.round(4).to_csv('R2_dependence_checks.csv', index=False)
note(DEP[['analysis', 'n', 'R', 'lo', 'hi', 'PI_newstudy_lo', 'PI_newstudy_hi', 'PI_newmix_lo', 'PI_newmix_hi']].round(2).to_string(index=False))
note('Variance components (A):', {c_: round(float(DEP.loc[0, c_]), 4) for c_ in DEP.columns if c_.startswith(('tau', 'var_', 'resid'))})
step('Dependence checks')

# ---- same PI definitions for the other Table 2 rows with k >= 10
for lab_, d_ in [('Heat >=80 C, flexural', cu[cu.matched.astype(bool) & (cu.agen >= 28) & (cu.level == 'Steam/hot >=80C') & (cu.pg == 'F')]),
                 ('Reference <120 MPa', H[H.ref_val < 120]), ('Reference 120-150 MPa', H[(H.ref_val >= 120) & (H.ref_val < 150)])]:
    r_ = summ(fit3(d_), d_.Paper_ID.nunique(), lab_, len(d_))
    note(f'[R1b] {lab_}: R {r_["R"]:.2f}; PI new study {r_["PI_newstudy_lo"]:.2f}-{r_["PI_newstudy_hi"]:.2f}; PI new mixture in new study {r_["PI_newmix_lo"]:.2f}-{r_["PI_newmix_hi"]:.2f}')

# ---- heat factor at 5% and 25% silica fume, with CIs (model M5)
D = g[g.Property.str.contains('Compress') & (g.family == 'Curing')].copy()
D['age'] = pd.to_numeric(D.Test_age_d, errors='coerce')
for col in ['wb_allbinder', 'SF_pct_binder', 'Fibre_Vf_pct']: D[col] = pd.to_numeric(D.Mix_UID.map(mm[col]), errors='coerce')
D['lv'] = D.apply(curlevel, axis=1); D['heat'] = D.lv.isin(heat).astype(int); D['cold'] = (D.lv == 'Low temp <15C').astype(int)
D = D.dropna(subset=['age', 'wb_allbinder', 'SF_pct_binder', 'Fibre_Vf_pct']); D = D[D.age > 0]
D['y'] = np.log(D.Value); D['la'] = np.log(D.age); D['wb'] = (D.wb_allbinder - 0.20) / 0.05
D['sf'] = (D.SF_pct_binder - 15) / 10; D['vf'] = D.Fibre_Vf_pct; D = D.rename(columns={'Mix_UID': 'mix'})
f5 = 'y~la+wb+sf+vf+heat+cold+heat:sf'
m5 = smf.mixedlm(f5, D, groups='Paper_ID', re_formula='1', vc_formula={'mixv': '0+C(mix)'}).fit(reml=False)
o5 = smf.ols(f5, D).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(D.Paper_ID)[0]})
kD = D.Paper_ID.nunique(); out = []
for sfp in [0, 5, 10, 15, 20, 25, 30]:
    x = (sfp - 15) / 10
    for nm, b, V, q in [('mixed model (z)', m5.fe_params, m5.cov_params().loc[m5.fe_params.index, m5.fe_params.index], stats.norm.ppf(.975)),
                        ('cluster-robust (t, k-1)', o5.params, o5.cov_params(), stats.t.ppf(.975, kD - 1))]:
        est = b['heat'] + x * b['heat:sf']; var = V.loc['heat', 'heat'] + x**2 * V.loc['heat:sf', 'heat:sf'] + 2 * x * V.loc['heat', 'heat:sf']
        out.append(dict(SF_pct=sfp, method=nm, factor=np.exp(est), lo=np.exp(est - q * np.sqrt(var)), hi=np.exp(est + q * np.sqrt(var))))
HF = pd.DataFrame(out); HF.round(3).to_csv('R2_heat_factor_by_silica_fume.csv', index=False)
note('\n[R2] Heat-curing factor by silica-fume share (model M5; 929 values, 28 studies):'); note(HF.round(2).to_string(index=False))
note('SF range in data:', round(D.SF_pct_binder.min(), 1), '-', round(D.SF_pct_binder.max(), 1), '% ; heat-cured values by SF<10 / 10-20 / >20:',
     [int(((D.heat == 1) & m_).sum()) for m_ in [D.SF_pct_binder < 10, D.SF_pct_binder.between(10, 20), D.SF_pct_binder > 20]])
step('Heat factor CIs')

# ---- factorial pooling, written out
gg = g[(g.family == 'Curing') & g.Property.str.contains('Compress')].copy()
gg['lv'] = gg.Curing_type.astype(str) + '|' + gg.Curing_T_C.astype(str) + '|' + gg.Curing_duration_h.astype(str)
gg['y'] = np.log(gg.Value); gg['a'] = pd.to_numeric(gg.Test_age_d, errors='coerce'); FR = []
for (pid, age), d in gg[gg.a == 28].groupby(['Paper_ID', 'a']):
    cell = d.groupby(['Mix_UID', 'lv']).y.mean().unstack().dropna(axis=1, thresh=2).dropna()
    if cell.shape[0] >= 2 and cell.shape[1] >= 2:
        gm = cell.values.mean(); ssm = cell.shape[1] * ((cell.mean(1) - gm)**2).sum(); ssc = cell.shape[0] * ((cell.mean(0) - gm)**2).sum()
        tot = ((cell.values - gm)**2).sum()
        FR.append(dict(Paper_ID=pid, m=cell.shape[0], c=cell.shape[1], SS_mix=ssm, SS_cur=ssc, SS_int=tot - ssm - ssc, SS_tot=tot))
FR = pd.DataFrame(FR); FR.round(5).to_csv('R2_factorial_sums_of_squares.csv', index=False)
pool = FR[['SS_mix', 'SS_cur', 'SS_int']].sum() / FR.SS_tot.sum() * 100
eq = (FR[['SS_mix', 'SS_cur', 'SS_int']].div(FR.SS_tot, axis=0) * 100).mean()
note('\n[R3] Factorial (8 designs at 28 d): pooled = sum of component SS / sum of total SS (weights = each design total SS):', pool.round(1).to_dict(),
     '| equal-weight mean of design shares:', eq.round(1).to_dict(), '| design SS_tot share of pooled total (%):',
     (100 * FR.SS_tot / FR.SS_tot.sum()).round(1).tolist())
step('Factorial pooling')


# =====================================================================  ROUND 3 + FINAL-ROUND CHECKS (reviewer queries)
mt3 = E[(E.family == 'Curing') & E.matched.astype(bool)]
H80c = mt3[(mt3.level == 'Steam/hot >=80C') & (mt3.pg == 'C')]
Hd = H80c[H80c.agen >= 28].copy()
note('\n[C1] Figure-read pairs in the headline set:', int(Hd.fig.sum()), 'of', len(Hd), '| studies with any:', int(Hd.groupby('Paper_ID').fig.any().sum()), 'of', Hd.Paper_ID.nunique())
rgn = np.random.default_rng(11); Rs = []
reps = range(300); reps = tqdm(reps, desc='Figure-read noise', leave=False) if tqdm else reps
for _ in reps:
    d_ = Hd.copy(); fm_ = d_.fig.values
    v_ = d_.val.values + np.where(fm_, rgn.uniform(-3, 3, len(d_)), 0); r_ = d_.ref_val.values + np.where(fm_, rgn.uniform(-3, 3, len(d_)), 0)
    d_['lnR'] = np.log(v_ / r_); Rs.append(ml3(d_)['R'])
note('[C1] +/-3 MPa noise on figure-read values (300 reps): factor median %.3f, 2.5-97.5%% %.3f-%.3f' % (np.median(Rs), *np.percentile(Rs, [2.5, 97.5])))
fr = smf.mixedlm('lnR ~ fig', Hd.assign(fig=Hd.fig.astype(int)), groups='Paper_ID', re_formula='1', vc_formula={'mix': '0+C(Mix_UID)'}).fit(reml=True)
note('[C1] Figure-read vs table-read pairs: difference %.3f (SE %.3f, p %.2f)' % (fr.fe_params['fig'], fr.bse_fe['fig'], fr.pvalues['fig']))

clu = pd.factorize(D.Paper_ID)[0]; G = clu.max() + 1
oc = smf.ols(f5, D).fit(cov_type='cluster', cov_kwds={'groups': clu}); t0 = oc.params['heat:sf'] / oc.bse['heat:sf']
r0 = smf.ols(f5.replace('+heat:sf', ''), D).fit(); fit0, e0 = r0.fittedvalues.values, r0.resid.values
rgn = np.random.default_rng(5); ts = []; Dd = D.copy()
reps = range(999); reps = tqdm(reps, desc='Wild bootstrap', leave=False) if tqdm else reps
for _ in reps:
    Dd['y'] = fit0 + e0 * rgn.choice([-1, 1], G)[clu]
    oo = smf.ols(f5, Dd).fit(cov_type='cluster', cov_kwds={'groups': clu}); ts.append(oo.params['heat:sf'] / oo.bse['heat:sf'])
note('[C2] OLS heat:sf %.3f, CR1 p %.4f; wild cluster bootstrap (Rademacher, null imposed, 999 draws) p %.3f; %d clusters' % (oc.params['heat:sf'], oc.pvalues['heat:sf'], np.mean(np.abs(ts) >= abs(t0)), G))
loo = {}
ids_ = D.Paper_ID.unique(); ids_ = tqdm(ids_, desc='Leave-one-study-out', leave=False) if tqdm else ids_
for p_ in ids_:
    try: loo[p_] = smf.mixedlm(f5, D[D.Paper_ID != p_], groups='Paper_ID', re_formula='1', vc_formula={'mixv': '0+C(mix)'}).fit(reml=False).fe_params['heat:sf']
    except Exception: pass
sl = pd.Series(loo).sort_values(); note('[C2] Leave-one-study-out heat:sf: min', sl.index[0], round(sl.iloc[0], 3), '| max', sl.index[-1], round(sl.iloc[-1], 3))

St = S['Studies']; St['ref'] = St.Ref_no.astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
ex13 = ['R25', 'R13', 'R14']
c2_ = C_[~C_.Paper_ID.isin(ex13)]
note('[C3] Without studies R25, R13 and R14: removed', len(C_) - len(c2_), 'values; median %.1f MPa; below 150 MPa %.0f%%' % (c2_.v.median(), 100 * (c2_.v < 150).mean()))
dd_ = C_[pd.to_numeric(C_.age, errors='coerce').notna()]
note('[C3] Undated values:', len(C_) - len(dd_), '| dated only: %d values, %d studies, median %.1f MPa, %.0f%% below 150' % (len(dd_), dd_.Paper_ID.nunique(), dd_.v.median(), 100 * (dd_.v < 150).mean()))
for col in ['SF_pct_binder', 'wb_allbinder']:
    ms = Hd[col].isna(); note('[C4] Headline pairs missing', col, ':', int(ms.sum()), 'pairs,', Hd[ms].Paper_ID.nunique(), 'studies')
note('[C4] Headline reference types:', Hd.ref_type.value_counts().to_dict())
both = H80c[H80c.agen.notna()].copy(); both['late'] = (both.agen >= 28).astype(int)
stl = both.groupby('Paper_ID').late.agg(['min', 'max']); b2_ = both[both.Paper_ID.isin(stl[(stl['min'] == 0) & (stl['max'] == 1)].index)]
fa = smf.mixedlm('lnR ~ late', b2_, groups='Paper_ID', re_formula='1', vc_formula={'mix': '0+C(Mix_UID)'}).fit(reml=True)
note('[C5] Within-study acceleration: %d studies, %d pairs; early %.2f -> late %.2f; difference %.3f (SE %.3f)' % (b2_.Paper_ID.nunique(), len(b2_), np.exp(fa.fe_params['Intercept']), np.exp(fa.fe_params.sum()), fa.fe_params['late'], fa.bse_fe['late']))
cub = E[(E.family == 'Specimen') & (E.pg == 'C') & E['shape'].astype(str).str.contains('Cube')]
f2_ = smf.mixedlm('lnR ~ 1', cub, groups='Mix_UID').fit(reml=True); kq = stats.t.ppf(.975, cub.Paper_ID.nunique() - 1)
note('[C6] Other cube sizes, two-level fallback: %.2f (%.2f-%.2f)' % tuple(np.exp(f2_.fe_params.iloc[0] + np.array([0, -kq, kq]) * f2_.bse_fe.iloc[0])))
step('Round 3 checks')

# ---- deterministic carbon sensitivity (Table S7)
Mx = S['Mixes'].drop_duplicates('Mix_UID').copy()
fv = lambda M, c_: pd.to_numeric(M[c_], errors='coerce').fillna(0) if c_ in M else 0
EF0 = {'Cement_kg': 0.82, 'SF_kg': 0.02, 'FlyAsh_kg': 0.008, 'FA_kg': 0.008, 'Slag_kg': 0.083, 'MK_kg': 0.33, 'Sand_kg': 0.0025,
       'QuartzPowder_kg': 0.023, 'Quartz_kg': 0.023, 'LimestonePowder_kg': 0.01, 'SP_kg': 0.72, 'Fibre_kg': 1.49}
Hc = Hd[Hd.level == 'Steam/hot >=80C']
def carbon(EF, emult=1.0):
    M = Mx.copy(); fk = fv(M, 'Fibre_kg'); M['Fe'] = np.where(fk > 0, fk, pd.to_numeric(M.Fibre_Vf_pct, errors='coerce').fillna(0) * 78.5)
    M['co2'] = sum((M['Fe'] if k_ == 'Fibre_kg' else fv(M, k_)) * v_ for k_, v_ in EF.items()); M.loc[~(fv(M, 'Cement_kg') > 0), 'co2'] = np.nan
    Hh = Hc.merge(M[['Mix_UID', 'co2']], on='Mix_UID').dropna(subset=['co2'])
    ck = emult * 49.27 * pd.to_numeric(Hh.dur, errors='coerce').fillna(72).clip(upper=216) / 72 * 0.521
    sm_ = (100 * (((Hh.co2 + ck) / Hh.val) / (Hh.co2 / Hh.ref_val) - 1)).groupby(Hh.Paper_ID).median()
    return dict(median_change_pct=round(sm_.median(), 1), studies=len(sm_), studies_worse=int((sm_ > 0).sum()), energy_share_pct=round(100 * (ck / Hh.co2).median(), 1))
rngs = {'Cement_kg': (0.735, 0.85), 'SF_kg': (0.004, 0.35), 'Sand_kg': (0.0025, 0.0117), 'SP_kg': (0.72, 3.09), 'Fibre_kg': (1.49, 2.31), 'FlyAsh_kg': (0.008, 0.05)}
scen = [('Adopted factors', EF0, 1)]
for k_, (lo_, hi_) in rngs.items():
    for tg, v_ in (('low', lo_), ('high', hi_)):
        e_ = dict(EF0); e_[k_] = v_
        if k_ == 'FlyAsh_kg': e_['FA_kg'] = v_
        scen.append((f'{k_} {tg} ({v_})', e_, 1))
for tg, mu in (('x0.5', 0.5), ('x2', 2)):
    scen.append((f'Analyst-selected factors {tg}', {k_: (v_ * mu if k_ in ['Slag_kg', 'MK_kg', 'QuartzPowder_kg', 'Quartz_kg', 'LimestonePowder_kg'] else v_) for k_, v_ in EF0.items()}, 1))
lo_all = {**EF0, **{k_: v_[0] for k_, v_ in rngs.items()}, 'FA_kg': 0.008}; hi_all = {**EF0, **{k_: v_[1] for k_, v_ in rngs.items()}, 'FA_kg': 0.05}
scen += [('All factors low', lo_all, 1), ('All factors high', hi_all, 1), ('Curing energy x0.5', EF0, 0.5), ('Curing energy x2', EF0, 2), ('All low, energy x2', lo_all, 2)]
CS = pd.DataFrame([dict(scenario=n_, **carbon(e_, mu)) for n_, e_, mu in scen]); CS.to_csv('Carbon_sensitivity.csv', index=False)
note('\n[C7] Carbon sensitivity (Table S7):'); note(CS.to_string(index=False))
step('Carbon sensitivity')

with open('key_numbers_combined.txt', 'w', encoding='utf-8') as fh: fh.write('\n'.join(KEY))
if bar: bar.close()
print('\nDONE in', round(time.time() - T0), 's  ->', OUT)
