import numpy as np
import math
def GetALLParents(obj):
    L=list()
    visited=set()
    def fn(obj):
        if obj not in visited:
            visited.add(obj)
            for p in obj.parents:
                    fn(p)
            L.append(obj)
    fn(obj)
    return L

def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad

class ValueArray():
    def __init__(self, data, parents=None, op=None):
        if isinstance(data, (np.ndarray, list, int, float, np.number)):
            self.data = np.asarray(data, dtype=np.float64)
        else:
            raise ValueError(f"Incorrect Input Dtype: {type(data)}")
        
        self.parents = [] if parents is None else parents
        self.op = op
        self.grad = np.zeros_like(self.data, dtype=np.float64)
        self.backfn = lambda: None
    
    def info(self):
        print(f"Shape : {self.data.shape} | Parents No : {len(self.parents)}")
    def __repr__(self):
        return f"{self.data} | ValueArr Obj"
    
    def __neg__(self):
        out=ValueArray(self.data*-1,[self],"Neg")
        def fn():
            self.grad+=-1*out.grad
        out.backfn=fn
        return out
    
    # x^y => x^(y-1)*y
    def __pow__(self, other):
        other=other if isinstance(other,ValueArray) else ValueArray(other)
        out=ValueArray(self.data**other.data,[self,other],"pow")
        def fn():
            self.grad += _unbroadcast((self.data ** (other.data - 1)) * other.data * out.grad, self.data.shape)
            safe_log = np.log(np.where(self.data > 0, self.data, 1.0))
            other_grad = np.where(self.data > 0, out.data * safe_log * out.grad, 0.0)
            other.grad += _unbroadcast(other_grad, other.data.shape)
        out.backfn=fn
        return out
    
    def __rpow__(self, other):
        other=other if isinstance(other,ValueArray) else ValueArray(other)
        return other**self
    
    def exp(self):
        out=ValueArray(np.exp(self.data),[self],"exp")
        def fn():
            self.grad+=out.data*out.grad
        out.backfn=fn
        return out
    
    def tanh(self):
        pass
    
    def ReLU(self):
        out=ValueArray(np.maximum(0,self.data),[self],"ReLU")
        def fn():
            self.grad+=(self.data>0)*out.grad
        out.backfn=fn
        return out
    
    def LeakyReLU(self,alpha=0.01):
        out = ValueArray(np.where(self.data > 0, self.data, alpha * self.data),[self],"LeakyReLU")
        def fn():
            self.grad+=np.where(self.data > 0, 1.0 ,alpha)*out.grad
        out.backfn=fn
        return out
    
    def __add__(self, other):
        other=other if isinstance(other,ValueArray) else ValueArray(other)
        out=ValueArray(self.data+other.data,[self,other],op="sum")
        def fn():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)
        out.backfn=fn
        return out
    def __radd__(self, other):
        return self+other
    
    def __mul__(self, other):
        other=other if isinstance(other,ValueArray) else ValueArray(other)
        out=ValueArray(self.data*other.data,[self,other],op="multiply")
        def fn():
            self.grad += _unbroadcast(other.data * out.grad, self.data.shape)
            other.grad += _unbroadcast(self.data * out.grad, other.data.shape)
        out.backfn=fn
        return out
    def __rmul__(self, other):
        return self*other
    
    def __matmul__(self, other):
        other = other if isinstance(other, ValueArray) else ValueArray(other)
        out = ValueArray(self.data @ other.data, [self, other], op="matmul")
        def fn():
            self.grad += _unbroadcast(out.grad @ np.swapaxes(other.data, -1, -2), self.data.shape)
            other.grad += _unbroadcast(np.swapaxes(self.data, -1, -2) @ out.grad, other.data.shape)
        out.backfn = fn
        return out
    
    def __sub__(self, other):
        other=other if isinstance(other,ValueArray) else ValueArray(other)
        return self + (-other)
    def __rsub__(self, other):
        return (-self) + other
    
    def __truediv__(self, other):
        other=other if isinstance(other,ValueArray) else ValueArray(other)
        out=ValueArray(self.data/other.data,[self,other],"divide")
        def fn():
            self.grad += _unbroadcast((1 / other.data) * out.grad, self.data.shape)
            other.grad += _unbroadcast((-self.data / (other.data ** 2)) * out.grad, other.data.shape)
        out.backfn=fn
        return out
    def __rtruediv__(self, other):
        other=other if isinstance(other,ValueArray) else ValueArray(other)
        return other / self
    
    def backward(self):
        self.grad+=1
        self.backfn()
        L=reversed(GetALLParents(self))
        for p in L:
            p.backfn()
            
    def sum(self,axis=None,keepdims=False):
        out=ValueArray(np.sum(self.data,axis),[self],"sum")
        def fn():
            grad = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else axis
                for ax in sorted(ax % self.data.ndim for ax in axes):
                    grad=np.expand_dims(grad, axis=ax)
            self.grad+=np.broadcast_to(grad, self.data.shape)
        out.backfn=fn
        return out
    
    def mean(self,axis=None,keepdims=False):
        s=self.sum(axis,keepdims)
        count=self.data.size//s.data.size
        return s/count



