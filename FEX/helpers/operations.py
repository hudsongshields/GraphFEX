import torch
from typing import Callable


EPS = 1e-6


def identity(x):
    return x


def square(x):
    return torch.square(x)


def safe_sqrt(x):
    return torch.sqrt(x.clamp(min=EPS))


def cube(x):
    return torch.pow(x, 3)


def fourth_power(x):
    return torch.pow(x, 4)


def safe_exp(x):
    return torch.exp(x)


def sigmoid(x):
    return torch.sigmoid(x)


def safe_reciprocal(x):
    denom = torch.where(torch.abs(x) < EPS, torch.full_like(x, EPS), x)
    return torch.reciprocal(denom)

def sin(x):
    return torch.sin(x)


def add(x, y):
    return torch.add(x, y)


def mul(x, y):
    return torch.mul(x, y)


def sub(x, y):
    return torch.sub(x, y)


def safe_div(x, y):
    denom = torch.where(torch.abs(y) < EPS, torch.full_like(y, EPS), y)
    return torch.div(x, denom)


UNARY_OPS = [
    identity,
    square,
    cube,
    fourth_power,
    safe_exp,
    sigmoid,
    # safe_reciprocal,
    sin,
]

BINARY_OPS = [
    add,
    mul,
    # sub,
    safe_div,
]