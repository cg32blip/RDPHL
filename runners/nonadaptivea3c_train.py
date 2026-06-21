from __future__ import division

import time

from datasets.data import get_data
from datasets.glove import Glove

import setproctitle

from models.model_io import ModelOptions

from agents.random_agent import RandomNavigationAgent

import random

from .train_util import (
    compute_loss,
    new_episode,
    run_episode,
    transfer_gradient_from_player_to_shared,
    transfer_gradient_to_shared,
    end_episode,
    reset_player,
    get_params,
)


def nonadaptivea3c_train(
    rank,
    args,
    create_shared_model,
    shared_model,
    initialize_agent,
    optimizer,
    res_queue,
    end_flag,
    barr1,
    barr2,
):

    glove = Glove(args.glove_file)
    scenes, possible_targets, targets = get_data(args.scene_types, args.train_scenes)

    random.seed(args.seed + rank)
    idx = [j for j in range(len(args.scene_types))]
    random.shuffle(idx)

    setproctitle.setproctitle("Training Agent: {}".format(rank))

    import torch

    torch.manual_seed(args.seed + rank)

    player = initialize_agent(create_shared_model, args, rank, gpu_id=-1)
    compute_grad = not isinstance(player, RandomNavigationAgent)

    model_options = ModelOptions()
    
    j = 0
    fix_cnt = True
    while not end_flag.value:
        total_reward = 0
        player.eps_len = 0
        start_time = time.time()
        new_episode(
            args, player, scenes[idx[j]], possible_targets, targets[idx[j]], glove=glove
        )
        player_start_time = time.time()

        params_list = [get_params(shared_model, -1)]
        model_options.params = params_list[-1]

        total_loss = 0

        while not player.done:
            total_reward = run_episode(player, args, total_reward, model_options, True)

        loss = compute_loss(args, player, -1, model_options)

        meta_gradient = torch.autograd.grad(
            loss["total_loss"],
            [v for _, v in params_list[0].items()],
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )

        if fix_cnt and (rank==2 or rank==10):
            print('fix for agent '+str(rank))
            for i in range(len(meta_gradient)):
                if meta_gradient[i] is not None:
                    meta_gradient[i].zero_()
            fix_cnt = False

        transfer_gradient_to_shared(meta_gradient, shared_model, -1)
        optimizer.step()

        for k in loss:
            loss[k] = loss[k].item()

        end_episode(
            player,
            res_queue,
            title=args.scene_types[idx[j]],
            total_time=time.time() - player_start_time,
            total_reward=total_reward,
        )

        reset_player(player)

        j = (j + 1) % len(args.scene_types)

    player.exit()
