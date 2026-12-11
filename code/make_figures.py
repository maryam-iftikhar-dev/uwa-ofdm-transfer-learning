"""Figures and summary tables from results/results_<tag>.json."""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

tag = sys.argv[1] if len(sys.argv) > 1 else 's10'
R = json.load(open(f'results/results_{tag}.json'))
os.makedirs('figures', exist_ok=True)
SNR = ['-10', '-5', '0', '5', '10', '15']
x = [int(s) for s in SNR]


def mean_over_seeds(d, key='ber'):
    if '-10' not in d:                                                 # per-seed dict
        arr = np.array([[d[sd][s][key] for s in SNR] for sd in d])
        return arr.mean(0), arr.std(0)
    return np.array([d[s][key] for s in SNR]), np.zeros(len(SNR))


M = R['main']
order = ['LS', 'MMSE', 'OMP', 'FC-NN, target data only', 'CNN, target data only', 'No TL (pre-trained only)',
         'TL, labelled data (paper)', 'TL, pilots only (proposed)']
style = {'TL, pilots only (proposed)': dict(color='C3', lw=2.5, marker='o'),
         'TL, labelled data (paper)': dict(color='C0', lw=2.5, marker='s')}
plt.figure(figsize=(7, 4.5))
rows = []
order = [k for k in order if k in M]
for k in order:
    m, s = mean_over_seeds(M[k])
    plt.semilogy(x, np.maximum(m, 1e-5), label=k, **style.get(k, dict(lw=1.2, marker='.', alpha=0.8)))
    rows.append((k, m))
plt.xlabel('SNR (dB)'); plt.ylabel('BER'); plt.grid(True, which='both', alpha=0.3)
plt.title('BER on the unseen target channel (red, Singapore)'); plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(f'figures/ber_vs_snr_{tag}.png', dpi=150)

with open(f'figures/summary_{tag}.md', 'w') as f:
    f.write('| Receiver | ' + ' | '.join(f'{s} dB' for s in SNR) + ' |\n|---|' + '---|' * len(SNR) + '\n')
    for k, m in rows:
        f.write(f'| {k} | ' + ' | '.join(f'{v:.4f}' for v in m) + ' |\n')
    f.write('\nMetrics at 10 dB (seed 0 for learned receivers)\n\n| Receiver | Acc | Prec | Rec | F1 | MCC | AUC |\n|---|---|---|---|---|---|---|\n')
    for k in order:
        d = M[k]['10'] if '-10' in M[k] else M[k]['0']['10']
        f.write(f"| {k} | {d['accuracy']:.4f} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['mcc']:.4f} | {d.get('auc', float('nan')):.4f} |\n")

if 'efficiency' in R:
    E = R['efficiency']
    plt.figure(figsize=(7, 4.5))
    for k, st in [('TL, labelled data (paper)', 'C0'), ('TL, pilots only (proposed)', 'C3'), ('CNN, target data only', 'C2')]:
        ns = sorted(E[k], key=int)
        v = [np.mean([r['10'] for r in E[k][n]]) for n in ns]
        e = [np.std([r['10'] for r in E[k][n]]) for n in ns]
        plt.errorbar([3 * int(n) for n in ns], v, yerr=e, label=k, color=st, marker='o', capsize=3)
    plt.xscale('log'); plt.yscale('log'); plt.xlabel('Target OFDM symbols used for adaptation (3 hydrophones)')
    plt.ylabel('BER at 10 dB'); plt.grid(True, which='both', alpha=0.3); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(f'figures/efficiency_{tag}.png', dpi=150)

if 'noise' in R:
    plt.figure(figsize=(9, 4))
    for i, kind in enumerate(['pink', 'impulsive']):
        plt.subplot(1, 2, i + 1)
        for k, d in R['noise'][kind].items():
            plt.semilogy(x, [max(d[s]['ber'], 1e-5) for s in SNR], marker='o', label=k)
        plt.title(f'{kind} ocean noise'); plt.xlabel('SNR (dB)'); plt.ylabel('BER'); plt.grid(True, which='both', alpha=.3)
        plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f'figures/noise_{tag}.png', dpi=150)

if 'pretrain' in R:
    h = R['pretrain']['history']
    plt.figure(figsize=(6, 3.5))
    plt.plot([r['epoch'] for r in h], [r['val_acc'] for r in h], marker='o', label='validation accuracy')
    plt.xlabel('epoch'); plt.ylabel('accuracy (SNR -5/5/15 dB mixed)'); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f'figures/pretrain_{tag}.png', dpi=150)
print(open(f'figures/summary_{tag}.md').read())
