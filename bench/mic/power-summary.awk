#!/usr/bin/awk -f
# Summarise bench/mic/power.sh output: per state, the mean of each round, then the median and spread over rounds
# (package W, battery W), and the mic's late hops per state.
#   awk [-v maxcpu=15] -f bench/mic/power-summary.awk results.tsv
# maxcpu: drop samples taken while the whole system was busier than this (%; column 9), i.e. other processes.
BEGIN { FS = "\t" }
NR == 1 { next }
$2 != "" && (maxcpu == "" || $9 == "" || $9 + 0 <= maxcpu + 0) {
    c[$2] += $9; cn[$2]++
    k = $1 SUBSEP $2
    p[k] += $4; b[k] += $5; n[k]++
    states[$2] = 1; rounds[$1] = 1
    if ($7 != "") { if (!(k in l0)) l0[k] = $7; l1[k] = $7 }
}
function sort(a, m,   i, j, t) { for (i = 2; i <= m; i++) for (j = i; j > 1 && a[j-1] > a[j]; j--) { t = a[j]; a[j] = a[j-1]; a[j-1] = t } }
function med(a, m) { return m % 2 ? a[(m+1)/2] : (a[m/2] + a[m/2+1]) / 2 }
END {
    printf "state\tpkg W median\tpkg W min-max (round means)\tbat W median\tbat W min-max\tlate hops\tsamples\tsys cpu %\n"
    split("off npu cpu", order, " ")
    for (o = 1; o <= 3; o++) {
        s = order[o]; if (!(s in states)) continue
        m = 0; late = 0
        for (r in rounds) { k = r SUBSEP s; if (n[k]) { m++; P[m] = p[k]/n[k]; B[m] = b[k]/n[k]; if (k in l1) late += l1[k] - l0[k] } }
        sort(P, m); sort(B, m)
        printf "%s\t%.2f\t%.2f-%.2f\t%.2f\t%.2f-%.2f\t%d\t%d\t%.1f\n", s, med(P, m), P[1], P[m], med(B, m), B[1], B[m], late, cn[s], c[s] / cn[s]
    }
}
