import math
import numpy

def getfull(obj):
    l=list()
    visited=set()
    def fn(obj):
        if obj not in visited:
            visited.add(obj)
            for p in obj.parents:
                    fn(p)
            l.append(obj)
    fn(obj)
    # l=list(dict.fromkeys(l))
    return l


class Value:
    def __init__(self,data,parents=(),op=None):
        self.data=data
        self.parents=parents
        self.grad=0
        self.backfn=lambda : None
    def info(self):
        print(f"Data : {self.data} | Operation : {self.op}")
        
    def __neg__(self):
        out=Value(-self.data,[self],"neg")
        def fn():
            self.grad+=-1*out.grad
        out.backfn=fn
        return out
    # self^other
    # x^y => y*x^(y-1) => (x^y)*ln(x)
    def __pow__(self, other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data**other.data,[self,other],"pow")
        def fn():
            self.grad+=other.data * (self.data**(other.data-1)) * out.grad
            if self.data>0:
                other.grad+= out.data*math.log(self.data)*out.grad
        out.backfn=fn
        return out
    
    def __rpow__(self, other):
            other=other if isinstance(other,Value) else Value(other)
            return other**self
        
    def exp(self):
        out=Value(math.exp(self.data),[self],"exp")
        def fn():
            self.grad+=out.data * out.grad
        out.backfn=fn
        return out
    
    def log(self):
        val = max(self.data, 1e-12)
        out = Value(math.log(val), [self], "log")
        def fn():
            self.grad += (1.0 / val) * out.grad
        out.backfn = fn
        return out

    
    def __add__(self, other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data+other.data,[self,other],"add")
        def fn():
            self.grad+=1 * out.grad
            other.grad+=1 * out.grad
        out.backfn=fn
        return out
    
    def tanh(self):
        e2x = (2 * self).exp()
        return (e2x - 1) / (e2x + 1)
    
    def ReLU(self):
        out=Value(max(0,self.data),[self],"ReLU")
        def fn():
            self.grad+=1 * out.grad if out.data>0 else 0
        out.backfn=fn
        return out
    
    def LeakyReLU(self,alpha=0.01):
        out=Value(alpha*self.data if self.data<0 else self.data,[self],"LeakyReLU")
        def fn():
            self.grad+=(1.0 if self.data>0 else alpha) * out.grad
        out.backfn=fn
        return out
    
    def __mul__(self, other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data*other.data,[self,other],"multiply")
        def fn():
            self.grad+=other.data*out.grad
            other.grad+=self.data*out.grad
        out.backfn=fn
        return out

    def __sub__(self, other):
        other=other if isinstance(other,Value) else Value(other)
        out=Value(self.data-other.data,[self,other],"subtract")
        def fn():
            self.grad+=out.grad
            other.grad+=-1*out.grad
        out.backfn=fn
        return out
    
    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data / other.data, [self, other], "div")
        def fn():
            self.grad += (1 / other.data) * out.grad
            other.grad += (-self.data / (other.data ** 2)) * out.grad
        out.backfn = fn
        return out
    
    def __rsub__(self, other):
        other=other if isinstance(other,Value) else Value(other)
        return other-self
    
    # other/y => x
    
    def __rtruediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return other/self
        
    
    def __radd__(self, other):
        return self.__add__(other)
    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __repr__(self):
        return f"Data : {self.data} | Operation : {self.op}"
    
    def backward(self):
        self.grad=1
        l=list(reversed(getfull(self)))
        for i in l:
            i.backfn()