"""Regenerate the principal aggregate plots without accessing research data."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output=parser.parse_args().output
    output.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]/'results'

    def read(name):
        with (root/name).open(encoding='utf-8',newline='') as file:
            return list(csv.DictReader(file))

    fig,ax=plt.subplots(figsize=(6.5,3.3),layout='constrained')
    effects=read('DEV_PRIMARY_COMPARISONS.csv')
    for i,r in enumerate(effects):
        ax.plot([float(r['adjusted_ci_lower_pp']),float(r['adjusted_ci_upper_pp'])],[i,i],'-|',
                color='#4e6473')
        ax.plot(float(r['delta_pp']),i,'o',color='#007f79')
    ax.set_yticks(list(range(len(effects))),[r['comparison'] for r in effects])
    ax.axvline(0,color='black',linewidth=.8)
    ax.axvline(1,color='#94632b',linewidth=.8,linestyle='--')
    ax.set(xlabel='AP difference (percentage points)',title='Gate B Dev: adjusted 98.33% intervals')
    fig.savefig(output/'DEV_PAIRED_AP.pdf')
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(8,3),layout='constrained')
    for ax,key,label in zip(axes,('average_precision','conll_f1'),('AP','CoNLL F1'),strict=True):
        for scope,offset in (('FULL',-.18),('STRICT',.18)):
            rows=read(f'HISTORICAL_TEST_{scope}.csv')
            ax.bar([i+offset for i in range(len(rows))],[100*float(r[key]) for r in rows],.36,label=scope)
        ax.set_xticks(list(range(len(rows))),[r['model'] for r in rows])
        ax.set(ylabel=f'{label} (%)',title=f'Historical Test: {label}')
    axes[1].legend()
    fig.savefig(output/'HISTORICAL_TEST_SCOPES.pdf')


if __name__=='__main__':
    main()
