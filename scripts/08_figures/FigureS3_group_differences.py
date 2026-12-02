#!/usr/bin/env python3
"""Figure S3: adjusted control-minus-mTBI group differences with 95% CrIs.

Plots 3 metric–ROI findings. Input is the existing corrected EMM posterior
summaries (not newly fitted or tested). Positive = higher control estimate.

Y-axis limits are set from the data (all credible intervals always visible).
Pass --ylim LOW HIGH to fix them; the script stops if any interval falls
outside fixed limits. Panels share one y-axis by default; FW-FA (A) and FD
(B, C) are in their own units, so pass --independent-y to give each panel its
own scale, or state the units in the caption.

Usage:
  python Figure_S3_group_difference_plot.py \
    --input-csv Figure_S3_group_differences_data.csv \
    --outdir FigureS3_group_difference_outputs
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

COMBOS=[('FW-FA','SS_r','(A) FW-FA','Right sagittal stratum'),
        ('FD','SS_r','(B) FD','Right sagittal stratum'),
        ('FD','SCR_r','(C) FD','Right superior corona radiata')]
TMS=['72h','3m','12m']
TM_LABELS=['72 h','3 m','12 m']


def minus_fmt(v, _pos):
    """Three decimals with a true minus sign (U+2212) instead of a hyphen."""
    txt = f'{v:.3f}'
    if txt in ('-0.000', '0.000'):
        return '0.000'
    return txt.replace('-', '\u2212')


def padded_limits(lo, hi, frac=0.08):
    span = max(hi - lo, 1e-9)
    pad = frac * span
    # Always keep zero (the no-difference line) inside the axis.
    return min(lo - pad, -pad / 2), max(hi + pad, pad / 2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-csv',type=Path,default=Path(__file__).with_name('Figure_S3_group_differences_data.csv'))
    parser.add_argument('--outdir',type=Path,default=Path(__file__).with_name('FigureS3_group_difference_outputs'))
    parser.add_argument('--dpi',type=int,default=600)
    parser.add_argument('--ylim',type=float,nargs=2,metavar=('LOW','HIGH'),default=None,
                        help='Fixed y-limits; the script stops if any interval falls outside them.')
    parser.add_argument('--independent-y',action='store_true',
                        help='Give each panel its own y-axis (FW-FA and FD are in different units).')
    args=parser.parse_args()
    df=pd.read_csv(args.input_csv)
    cols={'metric','tract','timepoint','posterior_mean','lower_95','upper_95'}
    if not cols.issubset(df.columns):raise ValueError(f'Missing columns: {cols-set(df.columns)}')
    for c in ['posterior_mean','lower_95','upper_95']:
        df[c]=pd.to_numeric(df[c],errors='raise')
    if df[list(cols)].isnull().any().any():raise ValueError('Missing EMM summary data')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9,
                         'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(8.4,3.35),sharey=not args.independent_y)
    x=np.arange(3)
    plotted=[]
    for ax,(metric,tract,panel_title,roi_title) in zip(axes,COMBOS):
        sub=df[(df.metric==metric)&(df.tract==tract)].set_index('timepoint')
        if set(sub.index)!=set(TMS) or len(sub)!=3:
            raise ValueError(f'Expected exactly 72h, 3m, 12m for {metric}/{tract}')
        sub=sub.loc[TMS]
        y=sub.posterior_mean.to_numpy(float)
        lo=sub.lower_95.to_numpy(float)
        hi=sub.upper_95.to_numpy(float)
        if not np.all((lo<=y)&(y<=hi)):
            raise ValueError(f'Invalid CI: {metric}/{tract}')
        plotted.append((ax,lo.min(),hi.max()))
        ax.axhline(0,color='0.35',linewidth=0.9,linestyle='--',zorder=1)
        ax.errorbar(x,y,yerr=np.vstack([y-lo,hi-y]),fmt='o-',
                    color='#245C87',markerfacecolor='#245C87',
                    markersize=5,linewidth=1.6,elinewidth=1.1,capsize=3,zorder=3)
        ax.set_xticks(x,TM_LABELS)
        ax.set_title(f'{panel_title}\n{roi_title}',fontweight='bold',pad=9)
        ax.grid(axis='y',color='0.88',linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='x',length=0,pad=7)
        ax.yaxis.set_major_formatter(FuncFormatter(minus_fmt))

    # Y-limits: data-driven unless fixed, and never cutting off an interval.
    all_lo=min(p[1] for p in plotted); all_hi=max(p[2] for p in plotted)
    if args.ylim is not None:
        low,high=args.ylim
        if all_lo<low or all_hi>high:
            raise ValueError(f'A credible interval ({all_lo:.4f} to {all_hi:.4f}) falls outside '
                             f'--ylim {low} {high}; widen the limits.')
        for ax,_,_ in plotted: ax.set_ylim(low,high)
    elif args.independent_y:
        for ax,lo_i,hi_i in plotted: ax.set_ylim(*padded_limits(lo_i,hi_i))
    else:
        axes[0].set_ylim(*padded_limits(all_lo,all_hi))
    print(f'Credible-interval range plotted: {all_lo:.4f} to {all_hi:.4f}')

    if args.independent_y:
        for ax in axes: ax.yaxis.set_tick_params(labelleft=True)
    axes[0].set_ylabel('Adjusted group difference\n(Control − mTBI)')
    fig.subplots_adjust(left=0.12,right=0.985,top=0.82,bottom=0.20,
                        wspace=0.38 if args.independent_y else 0.25)
    args.outdir.mkdir(parents=True,exist_ok=True)
    stem=args.outdir/'Figure_S3_adjusted_group_differences'
    # bbox_inches='tight' keeps the panel C title and the last tick label inside the image.
    save=dict(facecolor='white',bbox_inches='tight',pad_inches=0.05)
    fig.savefig(stem.with_suffix('.png'),dpi=args.dpi,**save)
    fig.savefig(stem.with_suffix('.tiff'),dpi=args.dpi,pil_kwargs={'compression':'tiff_lzw'},**save)
    fig.savefig(stem.with_suffix('.pdf'),**save)
    fig.savefig(stem.with_suffix('.svg'),**save)
    plt.close(fig)
    print('Saved figure outputs:',stem)
    print('Source:',args.input_csv)

if __name__=='__main__':main()