import numpy as np
import torch
import torch.nn as nn
import numpy.typing as npt
import json
from tqdm import tqdm
import os, time
import wandb


from cs336_basics.bpe_tokenizer import train_bpe, Tokenizer
from cs336_basics.ablations.architectures_revised import *
from cs336_basics.training_utils import *
from cs336_basics.training_utils import _to_device_and_compile
from cs336_basics.training_loop import *

CONFIG_PATH = "cs336_basics/config/config_tiny_story.json"
DATA_DIR = "data/processed_data"
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "tinystory_tokenids_train")
VAL_DATA_PATH = os.path.join(DATA_DIR, "tinystory_tokenids_val")

def get_val_iterator(val_data, batch_size, context_length,device):
    max_start = len(val_data) - context_length - 1
    stride = context_length
    for base in range(0,max_start,stride*batch_size):
        starts = np.arange(base, base+stride*batch_size, stride)
        starts = starts[starts <= max_start]
        if len(starts) != batch_size:
            break
        data = np.stack([val_data[start:start+context_length] for start in starts], axis = 0)
        labels = np.stack([val_data[start+1:start+1+context_length] for start in starts], axis = 0)

        data = torch.from_numpy(data).long().to(device)
        labels = torch.from_numpy(labels).long().to(device)

        yield (data,labels)


def train():
    
    #load config
    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
    args = {}
    for par in config.values():
        args.update(par)
    

    os.makedirs(args["save_path"], exist_ok=True)

    # load data np array
    dataset_train = np.memmap(TRAIN_DATA_PATH, dtype = np.int16, mode = "r")
    dataset_val = np.memmap(VAL_DATA_PATH, dtype = np.int16, mode = "r")

    #initialize optimizer and model
    model = Transformer_Lm_postNorm(**config['model'])
    model, device = _to_device_and_compile(model)
    # model = model.to('mps')
    device = "mps"
    print(f'model is running on {device}')
    optimizer = AdamW(model.parameters(), lr = args['lr'], weight_decay = args['weight_decay'])

    #define model save path
    model_path = args["save_path"]

    run = wandb.init(
        project=args.get("wandb_project", "tinystory"),
        name=f"Transformer_Lm_postNorm",
        group="ablations",
        config=config,  
    )
    wandb.define_metric("iter")
    wandb.define_metric("time/wall_s")
    wandb.define_metric("train/*", step_metric="iter")          
    wandb.define_metric("train_time/*", step_metric="time/wall_s")  
    wandb.define_metric("val/*", step_metric="iter")
    wandb.define_metric("val_time/*", step_metric="time/wall_s")

    #initiate time 
    train_t0 = time.perf_counter()

    #resume checkpoint
    start_iter = 0
    if "resume_checkpoint" in args:
        print(f"Resuming from checkpoint {args["resume_checkpoint"]}")
        resume_path = os.path.join(model_path,f"_{args['resume_checkpoint']}iter_.pt")
        start_iter = load_checkpoint(resume_path, model, optimizer)
        print(f"Resumed at iteration {start_iter}")

   

    for iteration in tqdm(range(start_iter, args['train_steps']), desc = 'Training'):
        model.train()
        #get batch data
        data = get_batch(dataset_train, args["batch_size"], args["context_length"], device)
        inputs,labels = data

        #train the model
        output = model(inputs)
        loss = cross_entropy(output.reshape(-1,output.shape[-1]), labels.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        if "clip_grad_norm" in args:
            gradient_clipping(model.parameters(),args["clip_grad_norm"])

        #lr scheduler
        lr = learning_rate_schedule(
            iteration, args['lr'], args['min_lr'], args['warmup_iters'], args['cosine_iters']
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        optimizer.step()

        wall_time_s = time.perf_counter() - train_t0
        print(f"traning loss at iteration {iteration} is {loss.item()} at time {wall_time_s}")
        wandb.log({
                    "iter": iteration + 1,
                    "time/wall_s": wall_time_s,
                    "train/loss": loss.item(),
                    "train/lr": lr,
                    "train_time/loss": loss.item(),  # 专门给“按时间”画的副本
                })


        #validation
        if (iteration+1) % args["val_interval"] == 0:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for x_val,y_val in get_val_iterator(dataset_val,args["batch_size"], args["context_length"], device):
                    val_logits = model(x_val)
                    val_loss = cross_entropy(
                        val_logits.reshape(-1, val_logits.shape[-1]),
                        y_val.reshape(-1)
                    )
                    val_losses.append(val_loss.item())
            val_loss_mean = np.mean(val_losses)
            print(f"iter {iteration:05d}: VALID loss = {val_loss_mean:.4f}")
            wall_time_s = time.perf_counter() - train_t0
            wandb.log({
                    "iter": iteration + 1,
                    "time/wall_s": wall_time_s,
                    "val/loss": float(val_loss_mean),
                    "val_time/loss": float(val_loss_mean),  # 专门给“按时间”画的副本
                })

        #save checkpoints
        if (iteration+1) % args["save_interval"] == 0:
            ckpt_name = os.path.join(args["save_path"], f"_{iteration+1}iter_.pt")
            save_checkpoint(model,optimizer,iteration+1,ckpt_name)
            print(f"Checkpoint saved to {ckpt_name}")
    run.finish()


if __name__ == "__main__":
    train()