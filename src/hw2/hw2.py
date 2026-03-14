

import os
import math
from hw2_tests import (test_Add, 
                       test_Subtract, 
                       test_Divide, 
                       test_Power,  
                       test_Log,
                       test_Exp,  
                       test_compute_gradients, 
                       test_cross_entropy_loss, 
                       test_error,  
                       test_train_sgd)


class Variable:
    def __init__(self, value, function = None, parents=None):
        """
        Initialize the variable with its needed properties.
        """
        self.value = value
        self.grad = None
        self.function = function
        self.parents = parents
        self.num_children = 0

    ### these functions will call later implementations you develop
    def __repr__(self): return f"Variable({self.value}, grad={self.grad})"
    def __add__(self, other): return Add()(self, other)
    def __sub__(self, other): return Subtract()(self, other)
    def __mul__(self, other): return Multiply()(self, other)
    def __truediv__(self, other): return Divide()(self, other)
    def __neg__(self): return Negate()(self)
    def __pow__(self, d): return Power(d)(self)
    def log(self): return Log()(self)
    def exp(self): return Exp()(self)
    
class Function:
    def __call__(self, *args):
        """
        Construct a node in the computation graph via calling the function
        """
        value = self.forward(*[a.value for a in args])
        for p in args:
            p.num_children += 1
        return Variable(value, function=self, parents=args)
    
    def forward(self, input):
        raise NotImplementedError
    
    def backward(self, grad, input):
        raise NotImplementedError

class Multiply(Function):
    def forward(self, x, y): 
        """
        Compute the forward pass, in this case multiplying x and y
        Input:
            x: float - first argument
            y: float - second argument
        Output:
            float - equal to x * y
        """
        return x*y
    
    def backward(self, grad, x, y):
        """
        Compute the product of grad and each partial derivative of the function.
        Input:
            grad: float - incoming derivative
            x: float - first argument (to the original forward call)
            y: float - second argument (to the original forward call)
        Output:
            list[float] - list of floats for the products of grad and each
                          partial derivative of the function
        """
        return [y*grad, x*grad]

class Negate(Function):
    def forward(self, x):
        return -x
    def backward(self, grad, x):
        return [-grad]

class Add(Function):
    def forward(self, x, y): 
        return x+y
    def backward(self, grad, x, y):
        return [grad, grad]
