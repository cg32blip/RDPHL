from __future__ import division

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.net_util import norm_col_init, weights_init
import cv2

import os
import cv2
import random
import time
import matplotlib.pyplot as plt

from .model_io import ModelOutput

def functional_lstm_cell(input, hidden, params):
    hx, cx = hidden

    gates = (F.linear(input, params["weight_ih"], params["bias_ih"]) +
            F.linear(hx, params["weight_hh"], params["bias_hh"]))
    
    ingate, forgetgate, cellgate, outgate = gates.chunk(4, 1)
    
    ingate = torch.sigmoid(ingate)
    forgetgate = torch.sigmoid(forgetgate)
    cellgate = torch.tanh(cellgate)
    outgate = torch.sigmoid(outgate)
    
    cy = (forgetgate * cx) + (ingate * cellgate)
    hy = outgate * torch.tanh(cy)
    
    return hy, cy


class HebbianPlasticLinear(nn.Module):
    def __init__(self, channels, eta=0.1):
        super().__init__()
        self.channels = channels
        self.eta = float(eta)

        self.weight = nn.Parameter(torch.Tensor(channels))   
        self.alpha = nn.Parameter(torch.Tensor(channels))    
        self.bias = nn.Parameter(torch.zeros(channels))      
        self.gate_param = nn.Parameter(torch.zeros(channels)) 

        self.register_buffer('hebb', torch.zeros(channels))                 
        self.register_buffer('step_counter', torch.tensor(0, dtype=torch.long))   
        self.register_buffer('episode_step', torch.tensor(0, dtype=torch.long)) 

        nn.init.uniform_(self.weight, -0.1, 0.1)
        nn.init.normal_(self.alpha, mean=0.8, std=0.1)  
        nn.init.zeros_(self.bias)
        self.gate_param.data.fill_(2.197) 

    def reset_hebb(self, reset_step_counter=False):
        self.hebb.zero_()
        self.episode_step.zero_()
        if reset_step_counter:
            self.step_counter.zero_()

    def forward(self, x, params=None, return_hebb=False):
        """
        x: [B, C]
        """
        B, C = x.shape

        self.step_counter += 1
        self.episode_step += 1

        if params is None:
            weight = self.weight
            alpha = self.alpha
            bias = self.bias
            gate_param = self.gate_param
        else:
            weight = params.get("hebb_post.weight", self.weight)
            alpha = params.get("hebb_post.alpha", self.alpha)
            bias = params.get("hebb_post.bias", self.bias)
            gate_param = params.get("hebb_post.gate_param", self.gate_param)

        # alpha
        alpha = torch.nan_to_num(alpha, nan=0.0, posinf=0.0, neginf=0.0)
        alpha_eff = alpha / (1.0 + alpha.abs())   # [-1,1]

        # hebb
        hebb_safe = torch.clamp(self.hebb, -100.0, 100.0) 
        w_eff = weight + alpha_eff * hebb_safe   # [C]

        y = x * w_eff.view(1, C) + bias.view(1, C)   # [B, C]

        y = torch.clamp(y, -100.0, 100.0) 
    
        update = (torch.tanh(2 * x * y)).mean(dim=0)  
        decay = 0.96

        with torch.no_grad():
            self.hebb.mul_(decay)
            self.hebb.add_(self.eta * update)
        hebb_new = self.hebb
        hebb_used = hebb_new

        g_hebb = torch.sigmoid(gate_param).view(1, C)
        out = x + g_hebb*y

        return out


class BaseModel(torch.nn.Module):
    def __init__(self, args):
        action_space = args.action_space
        target_embedding_sz = args.glove_dim
        resnet_embedding_sz = args.hidden_state_sz
        hidden_state_sz = args.hidden_state_sz
        super(BaseModel, self).__init__()
        self.embed_state = nn.Conv1d(resnet_embedding_sz, 64, 1)
        self.embed_glove = nn.Conv1d(target_embedding_sz, 64, 1)
        self.embed_action = nn.Conv1d(action_space, 64, 1)
        self.embed_memory = nn.Conv1d(hidden_state_sz, 64, 1)

        self.memory_alpha = nn.Conv1d(hidden_state_sz, 3, 1)

        self.lstm = nn.LSTMCell(3136, hidden_state_sz)
        num_outputs = action_space
        self.critic_linear = nn.Linear(hidden_state_sz, 1)
        self.actor_linear = nn.Linear(hidden_state_sz, num_outputs)

        self.apply(weights_init)

        self.hebb_post = HebbianPlasticLinear(channels=hidden_state_sz)

        self.actor_linear.weight.data = norm_col_init(
            self.actor_linear.weight.data, 0.01
        )
        self.actor_linear.bias.data.fill_(0)
        self.critic_linear.weight.data = norm_col_init(
            self.critic_linear.weight.data, 1.0
        )
        self.critic_linear.bias.data.fill_(0)

        self.lstm.bias_ih.data.fill_(0)
        self.lstm.bias_hh.data.fill_(0)

        self.dropout = nn.Dropout(p=args.dropout_rate)
        self.resnet_fc_weights = args.resnet_fc_weights
        self.resnet_avgpool = args.resnet_avgpool
        self.resnet_fc = args.resnet_fc

    def reset_plast(self):
        self.hebb_post.reset_hebb() 

    def embedding(self, target_object, view, framename, state, target, action_probs, memory, params):

        action_embedding_input = action_probs

        action = action_embedding_input.unsqueeze(2)
        state = state.reshape(-1, 512, 49)
        target = target.unsqueeze(0).unsqueeze(2)
        memory = memory.unsqueeze(2)

        if params is None:
            glove_embedding = self.embed_glove(target)
            state_embedding = self.embed_state(state)
            memory_embedding = self.embed_memory(memory)

            alpha = self.memory_alpha(memory)
        else:
            glove_embedding = F.conv1d(target, weight=params["embed_glove.weight"], bias=params["embed_glove.bias"])
            state_embedding = F.conv1d(state, weight=params["embed_state.weight"], bias=params["embed_state.bias"])
            memory_embedding = F.conv1d(memory, weight=params["embed_memory.weight"], bias=params["embed_memory.bias"])
            alpha = F.conv1d(memory, weight=params["memory_alpha.weight"], bias=params["memory_alpha.bias"])

        with torch.no_grad():
            state_map = state.reshape(-1, 512, 7, 7)  # [B, 512, 7, 7]
            avgpool = self.resnet_avgpool(state_map)         # [B, 512, 1, 1]
            features = torch.flatten(avgpool, 1)             # [B, 512]
            logits = self.resnet_fc(features)                # [B, num_classes]
            probs = F.softmax(logits, dim=1)                 # [B, num_classes]

            fc_weights = self.resnet_fc_weights              # [num_classes, 512]
            B = state.shape[0]
            cams = []

            state_flat = state_map.view(B, 512, -1)          # [B, 512, 49]

            for i in range(B):
                all_cams = fc_weights @ state_flat[i]        # [num_classes, 49]
                weighted_cam = (probs[i].unsqueeze(1) * all_cams).sum(0)  # [49]
                cam = weighted_cam.view(7, 7)
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                cams.append(cam.flatten())                  # [49]

        cam_stack = torch.stack(cams, dim=0)                 # [B, 49]
        cam_attention = F.softmax(cam_stack, dim=-1).unsqueeze(1)  # [B, 1, 49]

        attended_state = (state_embedding * cam_attention).sum(dim=-1, keepdim=True)  # [B, 64, 1]

        cam_att = F.normalize(attended_state, dim=1)  # [B, 64, 1]

        glove_att = F.normalize(glove_embedding)
        state_att = self.dropout(F.normalize(state_embedding))
        memory_att = F.normalize(memory_embedding)

        theta_ST = state_att.transpose(1, 2).bmm(glove_att).squeeze()
        theta_SM = state_att.transpose(1, 2).bmm(memory_att).squeeze()
        theta_CAM = state_att.transpose(1, 2).bmm(cam_att).squeeze()

        theta = torch.stack([theta_ST, theta_SM, theta_CAM])
        alpha = F.dropout(alpha, p=0.1, training=self.training)

        poten = F.softmax((theta.unsqueeze(0).transpose(1, 2).bmm(alpha).squeeze()), dim=0)
        out = (poten * F.relu(state_embedding)).view(-1, 3136)

        return out, out 
 

    def a3clstm(self, embedding, prev_hidden, params=None):
        """
        embedding: Tensor (batch, embedding_dim)  -> (B, 3136)
        prev_hidden: Tuple (hx, cx)
        """
        if params is None:
            hx, cx = self.lstm(embedding, prev_hidden)   # hx: [B, hidden_state_sz]
            hx_mod = self.hebb_post(hx)                  # [B, hidden_state_sz]
            x = hx_mod
            actor_out = self.actor_linear(x)
            critic_out = self.critic_linear(x)
        else:
            hx, cx = functional_lstm_cell(embedding, prev_hidden, {
                "weight_ih": params["lstm.weight_ih"],
                "weight_hh": params["lstm.weight_hh"],
                "bias_ih": params["lstm.bias_ih"],
                "bias_hh": params["lstm.bias_hh"]
            })
            if any(k.startswith("hebb_post.") for k in params.keys()):
                hx_mod = self.hebb_post(hx, params=params)
            else:
                hx_mod = self.hebb_post(hx)
            x = hx_mod

            critic_out = F.linear(x,
                                 weight=params["critic_linear.weight"],
                                 bias=params["critic_linear.bias"])
            actor_out = F.linear(x,
                                 weight=params["actor_linear.weight"],
                                 bias=params["actor_linear.bias"])

        return actor_out, critic_out, (hx_mod, cx)

    def forward(self, model_input, model_options):

        state = model_input.state
        (hx, cx) = model_input.hidden
        target = model_input.target_class_embedding
        action_probs = model_input.action_probs
        params = model_options.params
        framename = model_input.framename
        view = model_input.view
        target_object = model_input.target_object

        x, image_embedding = self.embedding(target_object, view, framename, state, target, action_probs, hx, params)
        actor_out, critic_out, (hx, cx) = self.a3clstm(x, (hx, cx), params)
 
        return ModelOutput(
            value=critic_out,
            logit=actor_out,
            hidden=(hx, cx),
            embedding=image_embedding
        )