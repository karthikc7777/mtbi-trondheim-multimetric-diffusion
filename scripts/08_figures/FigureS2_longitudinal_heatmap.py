#!/usr/bin/env python3
"""Focused Figure S2: three metric–ROI combinations with corrected findings.

Usage:
  python Figure_S2_focused.py --input-csv Table_S6_all_selection_qvalues.csv

Inputs use corrected post-refit longitudinal estimates / selected-family q values.
Symbols: ★ primary; † mean-signed-d selection sensitivity; ‡ all-43 sensitivity.

Colour: RdBu_r by default (positive = red), matching Figure 3. Use --cmap RdBu
to restore the previous direction. Positive beta = larger increase (or smaller
decrease) in controls than in mTBI (DeltaControl - DeltamTBI).
Colours show direction and size within each metric's own units; values are
printed in each cell.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable

CONTRASTS = ['DID_03-00','DID_12-03','DID_12-00']
COL_LABELS = ['72 h → 3 m','3 m → 12 m','72 h → 12 m']
COL_LABELS_WRAPPED = [x.replace(' → ', ' →\n') for x in COL_LABELS]
COMBOS = [('FWFA','SS_r','FW-FA · Right sagittal stratum'),
          ('FD','SS_r','FD · Right sagittal stratum'),
          ('FD','SCR_r','FD · Right superior corona radiata')]

def main():
    p=argparse.ArgumentParser(description='Compact Figure S2 using corrected Table S6 results')
    p.add_argument('--input-csv',type=Path,default=Path(__file__).with_name('Table_S6_all_selection_qvalues.csv'))
    p.add_argument('--outdir',type=Path,default=Path(__file__).with_name('FigureS2_focused_outputs'))
    p.add_argument('--cmap',default='RdBu_r',help='RdBu_r (positive = red, as in Figure 3) or RdBu')
    args=p.parse_args()
    df=pd.read_csv(args.input_csv)
    df['metric']=df['metric'].replace({'FW-FA':'FWFA','FW_FA':'FWFA'})
    names=['selected_tp00','selected_tp03','selected_tp12','selected_mean']
    for c in names:
        df[c]=df[c].astype(str).str.lower().eq('true')
    for c in ['estimate','q_tp00','q_tp03','q_tp12','q_mean','q_BH']:
        df[c]=pd.to_numeric(df[c],errors='coerce')
    vals=np.zeros((len(COMBOS),len(CONTRASTS)))
    syms=[['' for _ in CONTRASTS] for _ in COMBOS]
    audits=[]
    for i,(metric,tract,label) in enumerate(COMBOS):
        for j,contrast in enumerate(CONTRASTS):
            sub=df[(df.metric==metric)&(df.tract==tract)&(df.contrast==contrast)]
            if len(sub)!=1: raise ValueError(f'Expected one row: {metric}, {tract}, {contrast}; got {len(sub)}')
            row=sub.iloc[0]
            vals[i,j]=row.estimate
            primary=any(row[f'selected_{tp}'] and row[f'q_{tp}'] < .05 for tp in ['tp00','tp03','tp12'])
            mean=bool(row.selected_mean and row.q_mean<.05)
            full=bool(row.q_BH<.05)
            syms[i][j]=('★' if primary else '')+('†' if mean else '')+('‡' if full else '')
            audits.append(dict(metric=metric,tract=tract,contrast=contrast,estimate=row.estimate,
                               primary=primary,mean_d_sensitivity=mean,all_43_sensitivity=full,
                               markers=syms[i][j]))
    args.outdir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(audits).to_csv(args.outdir/'Figure_S2_focused_audit.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(7.4,3.35))
    bound=max(.01,float(np.max(np.abs(vals))))
    im=ax.imshow(vals,cmap=args.cmap,norm=TwoSlopeNorm(vcenter=0,vmin=-bound,vmax=bound),aspect='auto')
    ax.set_xticks(np.arange(len(CONTRASTS)),COL_LABELS_WRAPPED,fontsize=10)
    ax.set_yticks(np.arange(len(COMBOS)),[x[2] for x in COMBOS],fontsize=10)
    ax.set_xticks(np.arange(-.5,len(CONTRASTS),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(COMBOS),1),minor=True)
    ax.grid(which='minor',color='white',linewidth=2)
    ax.tick_params(which='minor',bottom=False,left=False)
    ax.tick_params(length=0,pad=8)
    for i in range(len(COMBOS)):
        for j in range(len(CONTRASTS)):
            # White text on strongly coloured cells so values stay readable.
            colour='white' if abs(vals[i,j])>0.6*bound else 'black'
            ax.text(j,i,f'{vals[i,j]:+.3f}'.replace('-','\u2212')+f'\n{syms[i][j]}',ha='center',va='center',fontsize=12,weight='normal',linespacing=1.4,color=colour)
    for sp in ax.spines.values():sp.set_visible(False)
    fig.subplots_adjust(left=.36,right=.78,top=.95,bottom=.18)
    cb=fig.colorbar(im,ax=ax,pad=.035,shrink=.84)
    # Two lines so the label fits within the figure height on every matplotlib version.
    cb.set_label('Group × time contrast β\n(ΔControl − ΔmTBI)',fontsize=9,labelpad=8)
    #cb.ax.set_title('β', fontsize=11, pad=6)
    cb.ax.tick_params(labelsize=8.5)
    stem=args.outdir/'Figure_S2_focused'
    # bbox_inches='tight' trims the unused white space around the heatmap and colour bar.
    for extension in ['png','pdf','tiff','svg']:
        kwargs={'facecolor':'white','bbox_inches':'tight','pad_inches':0.05,'bbox_extra_artists':[cb.ax.yaxis.label]}
        if extension in ('png','tiff'):kwargs['dpi']=600
        if extension=='tiff':kwargs.update(format='tiff',pil_kwargs={'compression':'tiff_lzw'})
        fig.savefig(f'{stem}.{extension}',**kwargs)
    plt.close(fig)
    print('Saved:',stem)
    print(pd.DataFrame(audits).loc[lambda x:x.markers!='',['metric','tract','contrast','markers']].to_string(index=False))

if __name__=='__main__':main()