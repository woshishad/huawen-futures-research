"""Convex multinomial elastic-net solver with explicit stationarity certificate.

Split each coefficient into nonnegative positive/negative parts so L1 becomes
a linear penalty; L-BFGS-B solves the same regularized softmax objective.
"""
import numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from sklearn.base import BaseEstimator,ClassifierMixin

class CertifiedSparseLogit(ClassifierMixin,BaseEstimator):
    def __init__(self,alpha=.003,l1_ratio=.8,tol=1e-5,max_iter=2000):
        self.alpha=alpha;self.l1_ratio=l1_ratio;self.tol=tol;self.max_iter=max_iter

    def fit(self,X,y,initial=None):
        X=np.asarray(X,dtype=np.float64,order='C');self.classes_,target=np.unique(y,return_inverse=True);n,d=X.shape;k=len(self.classes_);size=k*d
        W=np.zeros((k,d)) if initial is None else np.array(initial[0],float);bias=np.log(np.bincount(target,minlength=k)/n) if initial is None else np.array(initial[1],float)
        theta=np.r_[np.maximum(W,0).ravel(),np.maximum(-W,0).ravel(),bias]
        l1=self.alpha*self.l1_ratio;l2=self.alpha*(1-self.l1_ratio);eye=np.eye(k)[target];bounds=[(0,None)]*(2*size)+[(None,None)]*k
        def loss_grad(v):
            weight=(v[:size]-v[size:2*size]).reshape(k,d);z=X@weight.T+v[2*size:]
            loss=float(np.mean(logsumexp(z,axis=1)-z[np.arange(n),target])+l1*np.sum(v[:2*size])+.5*l2*np.sum(weight**2))
            residual=(softmax(z,axis=1)-eye)/n;gradient=residual.T@X+l2*weight;gb=residual.sum(0)
            return loss,np.r_[gradient.ravel()+l1,-gradient.ravel()+l1,gb]
        self.history_=[];total=0
        for budget in [self.max_iter,self.max_iter*2,self.max_iter*4,self.max_iter*8]:
            result=minimize(loss_grad,theta,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=budget,gtol=self.tol*.05,ftol=1e-15,maxls=50,maxcor=20))
            theta=result.x;total+=int(result.nit);value,grad=loss_grad(theta);projected=grad.copy();at_bound=theta[:2*size]<=1e-10;projected[:2*size][at_bound]=np.minimum(projected[:2*size][at_bound],0)
            error=float(np.max(np.abs(projected)));ok=error<=self.tol
            self.history_.append(dict(solver='L-BFGS-B nonnegative split',iterations=int(result.nit),evaluations=int(result.nfev),objective=float(value),projected_gradient=error,tolerance=self.tol,optimizer_message=str(result.message),converged=ok))
            print('SPARSE_CERTIFICATE',self.history_[-1],flush=True)
            if ok:break
        self.coef_=(theta[:size]-theta[size:2*size]).reshape(k,d);self.intercept_=theta[2*size:];self.n_iter_=np.array([total]);self.converged_=ok;self.n_features_in_=d
        if not ok:raise RuntimeError('Elastic-net objective has not reached the required stationarity tolerance')
        return self

    def predict_proba(self,X):return softmax(np.asarray(X)@self.coef_.T+self.intercept_,axis=1)
    def predict(self,X):return self.classes_[self.predict_proba(X).argmax(1)]
