from __future__ import division

import torch.nn as nn
from .basemodel import BaseModel
from .tcn import TemporalConvNet


class EOTP(BaseModel):
    def __init__(self, args):
        super(EOTP, self).__init__(args)
        self.args = args

        self.feature_size = args.hidden_state_sz + args.action_space
        self.learned_input_sz = args.hidden_state_sz + args.action_space

        self.num_steps = args.num_steps
