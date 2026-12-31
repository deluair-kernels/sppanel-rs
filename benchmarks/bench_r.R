f <- file("panel.bin","rb")
h <- readBin(f,"double",2)
n <- h[1]
t <- h[2]
col <- matrix(readBin(f,"double",4*n),4,n) + 1
y <- matrix(readBin(f,"double",n*t),t,n)
x <- matrix(readBin(f,"double",n*t),t,n)
close(f)
w <- matrix(0,n,n)
w[cbind(rep(seq_len(n),each=4),c(col))] <- 0.25
eig <- eigen(w,only.values=TRUE)$values
fit <- function(y,x,col,eig){
    u <- sweep(y,2,colMeans(y))
    p <- sweep(x,2,colMeans(x))
    z <- (u[,col[1,]] + u[,col[2,]] + u[,col[3,]] + u[,col[4,]])/4
    yy <- sum(u*u)
    xx <- sum(p*p)
    zz <- sum(z*z)
    xy <- sum(p*u)
    yz <- sum(u*z)
    xz <- sum(p*z)
    a <- yy-xy^2/xx
    b <- yz-xy*xz/xx
    c0 <- zz-xz^2/xx
    lo <- -0.9
    hi <- 0.9
    for (i in 1:48) {
        r <- (lo+hi)/2
        if (n*(b-r*c0) > (a-r*(2*b-r*c0))*Re(sum(eig/(1-r*eig)))) lo <- r else hi <- r
    }
    r <- (lo+hi)/2
    c((xy-r*xz)/xx,r,(a-r*(2*b-r*c0))/(n*(t-1)))
}
fit <- compiler::cmpfun(fit)
start <- Sys.time()
out <- fit(y,x,col,eig)
elapsed <- as.numeric(difftime(Sys.time(),start,units="secs"))
cat("RESULT",sprintf("%.17g",c(elapsed,out)),"\n")
