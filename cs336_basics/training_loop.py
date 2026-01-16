import numpy as np
import torch
import torch.nn as nn
import numpy.typing as npt

from cs336_basics.bpe_tokenizer import train_bpe, Tokenizer
from cs336_basics.architecture import *
from cs336_basics.training_utils import *


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    n = len(dataset)
    # n = 512 # for test
    #sample postion
    pos = np.random.randint(0, n-context_length, size = (batch_size,))

    #get sample
    data = np.stack([dataset[start:start+context_length] for start in pos], axis = 0)
    labels = np.stack([dataset[start+1:start+1+context_length] for start in pos], axis = 0)

    #transform data type
    data = torch.from_numpy(data).long().to(device)
    labels = torch.from_numpy(labels).long().to(device)

    return (data,labels)

def save_checkpoint(model, optimizer, iteration, out):
        """
        dump all the state from the first three parameters into the 
        file-like object out. You can use the state_dict method of both
        the model and the optimizer to get their relevant states 
        and use torch.save(obj, out) to dump  obj into out (PyTorch supports 
        either a path or a file-like object here). A typical choice is to
        have obj be a dictionary

        This function expects the following parameters:
        model: torch.nn.Module
        optimizer: torch.optim.Optimizer
        iteration: int
        out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
        """
        output = {}
        model_state_dict = model.state_dict()
        optimizer_state_dict = optimizer.state_dict()
        output['model_state'] = model_state_dict
        output['optimizer_state'] = optimizer_state_dict
        output['iteration'] = iteration
        torch.save(output, out)


def load_checkpoint(src, model, optimizer):
    """
    should load a checkpoint from src (path or file-
    like object), and then recover the model and optimizer states 
    from that checkpoint. Your function should return 
    the iteration number that was saved to the checkpoint. You can use
    torch.load(src) to recover what you saved in your save_checkpoint 
    implementation, and the load_state_dict method in both the model 
    and optimizers to return them to their previous states.

    This function expects the following parameters:
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    """
    state = torch.load(src)
    model_state_dict = state['model_state']
    optimizer_state_dict = state['optimizer_state']
    iteration = state['iteration']

    model.load_state_dict(model_state_dict)
    optimizer.load_state_dict(optimizer_state_dict)
    return iteration
