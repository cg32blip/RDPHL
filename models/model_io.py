class ModelOptions:
    def __init__(self, params=None):
        self.params = params


class ModelInput:
    """ Input to the model. """

    def __init__(
        self, state=None, hidden=None, target_class_embedding=None, action_probs=None,
    framename=None, view=None, goal_object = None):
        self.state = state
        self.hidden = hidden
        self.target_class_embedding = target_class_embedding
        self.action_probs = action_probs
        self.view = view
        self.goal_object = goal_object


class ModelOutput:
    """ Output from the model. """

    def __init__(self, value=None, logit=None, hidden=None, embedding=None, theta_ST = None):

        self.value = value
        self.logit = logit
        self.hidden = hidden
        self.embedding = embedding
        self.theta_ST = theta_ST
