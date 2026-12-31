clear all
set linesize 180
set more off
display "ENGINE " c(stata_version) " " "SE=" c(SE) " " c(born_date)
import delimited using w.csv, clear varnames(nonames) asdouble
mata: W=st_data(.,.)
mata: ids=1::rows(W)
import delimited using panel.csv, clear asdouble
mata: st_local("n",strofreal(rows(W)))
gen id=mod(_n-1,`n')+1
gen year=floor((_n-1)/`n')+1
xtset id year
spset id
spmatrix spfrommata WW = W ids, normalize(none)
timer clear
timer on 1
spxtregress y x, fe dvarlag(WW) tolerance(1e-12) ltolerance(1e-14) nrtolerance(1e-12)
timer off 1
timer list 1
scalar secs=r(t1)
matrix list e(b)
display "RESULT " %21.15g secs " " %24.17g el(e(b),1,1) " " %24.17g el(e(b),1,2) " " %24.17g el(e(b),1,3)^2
