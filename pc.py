import random

import numpy as np
import torch
import pyjuice as juice
from torch.utils.data import DataLoader, TensorDataset


class PCGaussian:
    def __init__(self):
        pass


class HCLTDiscrete:
    def __init__(self, num_cats):
        self.num_cats = num_cats

    def __str__(self):
        return f"HCLT Discrete - num_cats: {self.num_cats}:"


class HCLTGaussian(PCGaussian):
    def __init__(self):
        super().__init__()

    def __str__(self):
        return f"HCLT Gaussian"


class RATSPNDiscrete:
    def __init__(self, num_cats, depth, num_repetitions):
        self.num_cats = num_cats
        self.depth = depth
        self.num_repetitions = num_repetitions

    def __str__(self):
        return f"RAT-SPN Discrete - num_cats: {self.num_cats}, depth: {self.depth}, num_rep: {self.num_repetitions}"


class RATSPNGaussian(PCGaussian):
    def __init__(self, depth, num_repetitions):
        super().__init__()
        self.depth = depth
        self.num_repetitions = num_repetitions

    def __str__(self):
        return f"RAT-SPN Gaussian - depth: {self.depth}, num_rep: {self.num_repetitions}"


def seed_worker(worker_id):
    worker_seed = 42
    np.random.seed(worker_seed)
    random.seed(worker_seed)


g = torch.Generator()
g.manual_seed(42)


def setup_dataloader(data, pc_model, batch_size):
    batch_size = data.shape[0] if data.shape[0] < batch_size else batch_size
    if not isinstance(pc_model, PCGaussian):
        data = data.to(torch.long)
        #data = data.to(torch.uint8)
    return DataLoader(dataset=TensorDataset(data),
                      batch_size=batch_size,
                      worker_init_fn=seed_worker,
                      generator=g,
                      shuffle=False,
                      drop_last=False)


def query_samples(pc, pc_model, data, marginalize, device, normalize=None):
    data = data.to(device)
    marginalize = marginalize.to(device)
    if not isinstance(pc_model, PCGaussian):
        data = data.to(torch.long)
        # data = data.to(torch.uint8)

    result = juice.queries.marginal(pc, data=data, missing_mask=marginalize)
    # result = pc(data)

    if normalize:
        result_min = result.min()
        result_max = result.max()
        result = (result - result_min) / (result_max - result_min) * (normalize[1] - normalize[0]) + normalize[0]
    return result

# Code is based on the pyjuice example provided on github:
# https://github.com/Tractables/pyjuice/blob/main/examples/01_train_pc.py


def train_pc(data, num_epochs, num_latents, batch_size, pc_lr, device, pc_model):
    data = data.to(device)
    dataloader = setup_dataloader(data, pc_model, batch_size)
    ns = None
    if isinstance(pc_model, HCLTDiscrete):
        ns = juice.structures.HCLT(
            data.float().to(device),
            num_latents=num_latents,
            input_node_params={'num_cats': pc_model.num_cats}
        )

    elif isinstance(pc_model, HCLTGaussian):
        ns = juice.structures.HCLT(
            data.float().to(device),
            num_latents=num_latents,
            input_dist=juice.distributions.Gaussian(mu=torch.mean(data).item(), sigma=torch.std(data).item()),
            input_node_type=juice.distributions.Gaussian
        )

    elif isinstance(pc_model, RATSPNDiscrete):
        ns = juice.structures.RAT_SPN(num_vars=data.shape[1],
                                      num_latents=num_latents,
                                      depth=pc_model.depth,
                                      num_repetitions=pc_model.num_repetitions,
                                      input_node_params={"num_cats": pc_model.num_cats})
    elif isinstance(pc_model, RATSPNGaussian):
        ns = juice.structures.RAT_SPN(num_vars=data.shape[1],
                                      num_latents=num_latents,
                                      depth=pc_model.depth,
                                      num_repetitions=pc_model.num_repetitions,
                                      input_dist=juice.distributions.Gaussian(mu=torch.mean(data).item(),
                                                                              sigma=torch.std(data).item()),
                                      input_node_type=juice.distributions.Gaussian)

    #ns = juice.summate(*[ns.chs[0], juice.deepcopy(ns).chs[0]], num_node_blocks = 1)
    pc = juice.compile(ns)
    pc.to(device)
    optimizer = juice.optim.CircuitOptimizer(pc, lr=pc_lr, pseudocount=0.4, method="EM")

    for batch in dataloader:
        x = batch[0].to(device)

        lls = pc(x, record_cudagraph=True)
        lls.mean().backward()
        break

    for epoch in range(1, num_epochs + 1):
        train_ll = 0.0
        for batch in dataloader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            lls = pc(x)
            lls.mean().backward()
            train_ll += lls.mean().detach().cpu().numpy().item()
            optimizer.step()

        train_ll /= len(dataloader)
    print(f"Finished PC training")
    return pc