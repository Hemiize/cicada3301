import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import doubles_context as d, lp
B = d.B; o = d.obs['second']; n = d.n_dbl
print('\n=== full table ===')
print('observed doubles: rate %.4f, shape' % (n / d.runes), {b: round(o[b] / n, 2) for b in B})
print('rune  freq    shape(single/first/mid/last)   chi2 of shape (3 dof; >11.3 = rejected at 1%)')
for r in sorted(range(29), key=lambda r: d.freq[r]):
    t = sum(d.ctx[r].values())
    chi = sum((o[b] - n * d.ctx[r][b] / t) ** 2 / max(n * d.ctx[r][b] / t, 0.5) for b in B)
    print(f'{lp.LAT[r]:3s} {d.freq[r]/d.total:.4f}  ', ' '.join(f'{d.ctx[r][b]/t:.2f}' for b in B), f'   {chi:7.1f}')
