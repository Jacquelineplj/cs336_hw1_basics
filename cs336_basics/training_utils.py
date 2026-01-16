import torch
import torch.nn as nn
from collections.abc import Callable, Iterable
from typing import Optional
import math

def cross_entropy(inputs: torch.Tensor, targets: torch.Tensor):
    """:
    inputs:
    - Float[Tensor, " batch_size vocab_size"],
    - targets: Int[Tensor, " batch_size"]
    outputs the cross entropy Li = -log softmax(oi)[xi+1]
    """
    B,V = inputs.shape
    max_element = torch.max(inputs, dim = -1, keepdim = True).values
    exp_x = torch.exp(inputs - max_element)
    sum_exp_x = torch.log(torch.sum(exp_x, dim = -1)) + max_element.squeeze(-1)
    l = - torch.mean(inputs[torch.arange(B, device=inputs.device),targets] - sum_exp_x)
    return l

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr = 1e-5 , betas=(0.9, 0.999), eps = 1e-8, weight_decay = 1e-2):
        if lr < 0:
            raise ValueError(f"Invalid learning rate{lr}")
        beta_1,beta_2 = betas
        defaults = {'lr': lr, 'beta_1': beta_1, 'beta_2': beta_2, 'theta': eps, 'decay_rate': weight_decay}
        super().__init__(params, defaults)
    
    def step(self, closure:Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group['lr']
            beta_1, beta_2 = group['beta_1'], group['beta_2']
            theta = group['theta']
            decay_rate = group['decay_rate']
            group["t"] = group.get("t", 0) + 1
            t = group["t"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                m = state.get('m', torch.zeros_like(p))
                v = state.get('v', torch.zeros_like(p))
                grad = p.grad.data
                m  = beta_1 * m + (1-beta_1) * grad
                v = beta_2 * v + (1-beta_2) * grad**2
                lr_t = lr * math.sqrt(1-beta_2 ** t)/(1-beta_1 ** t)
                p.data -= lr_t*m/(torch.sqrt(v)+theta)
                p.data =  p.data - lr*decay_rate*p.data
                #update state
                state['m'],state['v'] = m,v
                state["t"] = t

        return loss

def learning_rate_schedule(t: int, alpha_max: float, alpha_min: float, t_w: int, t_c: int) -> float:
    """
    given the current iteration, the maximum learning rate, the minimum learning rate, 
    the number of warm-up iterations, and number of  annealing iterations

    return the learning rate at iteration t
    """
    if t < t_w:
        lr = t/t_w * alpha_max
    elif t_w <= t <= t_c:
        inside_term = (t - t_w)/(t_c - t_w) * math.pi
        lr = alpha_min + 0.5*(1+math.cos(inside_term))*(alpha_max - alpha_min)
    elif t > t_c:
        lr = alpha_min
    return lr

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """
    params = list(parameters)
    grads = [par.grad for par in params if par.grad is not None]
    if len(grads) == 0:
        return
    l2 = torch.zeros((), device=grads[0].device)
    for grad in grads:
        l2 += torch.sum(grad.float()*grad.float())
    l2 = torch.sqrt(l2)
    if l2 > max_l2_norm:
        scale =  max_l2_norm / (l2 + 1e-6)
        for par in parameters:
            if par.grad is not None:
                par.grad.data *= scale

def _to_device_and_compile(model):
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model = model.to(device)

    if device.type == "mps":
        model = torch.compile(model, backend="aot_eager")
    else:
        model = torch.compile(model)

    return model, device