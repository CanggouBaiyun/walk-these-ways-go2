TRAIN_CFG = {
    "policy": {
        "actor_hidden_dims": [512, 256, 128],
        "critic_hidden_dims": [512, 256, 128],
        "activation": "elu",
        "init_noise_std": 1.0,
        "adaptation_hidden_dims": [256, 128],
    },
    "algorithm": {
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "clip_param": 0.2,
        "gamma": 0.99,
        "lam": 0.95,
        "value_loss_coef": 1.0,
        "entropy_coef": 0.01,
        "learning_rate": 1e-3,
        "max_grad_norm": 1.0,
        "use_clipped_value_loss": True,
        "schedule": "adaptive",
        "desired_kl": 0.01,
        "adaptation_module_learning_rate": 1e-3,
    },
    "runner":{
        "num_steps_per_env": 24,
        "log_interval": 10,
        "save_interval": 100,
    },
}