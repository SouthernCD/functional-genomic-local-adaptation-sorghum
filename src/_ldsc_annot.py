"""Write one LDSC annotation from a PLINK BIM and two BIM-ordered bin arrays."""

from array import array
import gzip
import sys


def write_annotation(bim_file, annot_file, n_bins, n_sites, stream):
    """Read observed and shuffled foreground bin IDs, with -1 for unannotated sites."""
    bins = array('i')
    if bins.itemsize != 4:
        raise ValueError('Expected 32-bit bin IDs.')
    bins.fromfile(stream, 2 * n_sites)
    if stream.read(1) or min(bins) < -1 or max(bins) >= n_bins:
        raise ValueError('Invalid annotation bin array.')

    # Reuse the same one-hot fields for every site in a bin.
    fields = [b'\t0' * n_bins]
    for j in range(n_bins):
        fields.append(b'\t0' * j + b'\t1' + b'\t0' * (n_bins - j - 1))
    columns = [f'{label}{j:02d}' for label in ('obs', 'ref') for j in range(n_bins)]
    with open(bim_file, 'rb') as bim, gzip.open(annot_file, 'wb', compresslevel=1) as out:
        out.write(('CHR\tBP\tSNP\tCM\t' + '\t'.join(columns) + '\n').encode())
        count = 0
        for i, line in enumerate(bim):
            chrom, snp, cm, bp, _, _ = line.split()
            row = b'\t'.join((chrom, bp, snp, cm))
            out.write(row + fields[bins[i] + 1] + fields[bins[n_sites + i] + 1] + b'\n')
            count += 1
        if count != n_sites:
            raise ValueError(f'Unexpected number of sites in {bim_file}')


if __name__ == '__main__':
    write_annotation(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.stdin.buffer)
