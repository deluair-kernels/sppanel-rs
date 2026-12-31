clear all
set linesize 180
set more off
display "ENGINE " c(stata_version) " SE=" c(SE) " " c(born_date)
import delimited using w.csv, clear varnames(nonames) asdouble
mata: W=st_data(.,.)
import delimited using panel.csv, clear asdouble
mata:
n = rows(W)
t = st_nobs()/n
Y = rowshape(st_data(.,"y"),t)
X = rowshape(st_data(.,"x"),t)
ev = eigenvalues(W)
real rowvector fit(real matrix Y, real matrix X, real matrix W, complex vector ev) {
    n = cols(Y)
    t = rows(Y)
    u = Y :- mean(Y)
    p = X :- mean(X)
    z = u*W'
    G = cross((vec(u),vec(p),vec(z)),(vec(u),vec(p),vec(z)))
    a = G[1,1]-G[1,2]^2/G[2,2]
    b = G[1,3]-G[1,2]*G[2,3]/G[2,2]
    c = G[3,3]-G[2,3]^2/G[2,2]
    lo = -.9
    hi = .9
    for (j=1;j<=48;j++) {
        r = (lo+hi)/2
        if (n*(b-r*c)>(a-r*(2*b-r*c))*Re(sum(ev:/(1:-r*ev)))) lo=r
        else hi=r
    }
    r = (lo+hi)/2
    return(((G[1,2]-r*G[2,3])/G[2,2],r,(a-r*(2*b-r*c))/(n*(t-1))))
}
end
local reps=cond(_N<1000,200,1)
timer clear
timer on 1
mata: for (i=1;i<=`reps';i++) out=fit(Y,X,W,ev)
timer off 1
timer list 1
scalar secs=r(t1)/`reps'
mata: st_matrix("answer",out)
display "RESULT " %21.15g secs " " %24.17g answer[1,1] " " %24.17g answer[1,2] " " %24.17g answer[1,3]
