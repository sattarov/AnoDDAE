"""Entry point for running a single DDAE anomaly detection experiment."""
import argparse

import torch
import yaml

from src.data import load_data, split_data
from src.model import DDAE
from src.utils import (
    evaluate_anomaly_detection,
    get_batch_size,
    get_device,
    normalize_data,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run anomaly detection experiment.")
    parser.add_argument('--config', type=str, default='src/config.yaml',
                        help='Path to the config file.')
    return parser.parse_args()


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    config = load_config(args.config)
    seed = config.get('seed', 111)

    set_seed(seed)

    # Load data
    X, y = load_data(config['data']['path'], config['data']['name'])

    # Split first, then normalise. The scaler is fit on the training split only so
    # that held-out samples do not contribute to the normalisation statistics.
    x_train, x_test, y_train, y_test = split_data(
        X, y, train_setting=config['train']['setting'], random_state=seed
    )
    if config['data'].get('normalize', True):
        x_train = normalize_data(x_train)
        x_test = normalize_data(x_test, fit_on=x_train)
    else:
        x_train, x_test = x_train.astype('float32'), x_test.astype('float32')

    # Convert to tensors
    x_train = torch.tensor(x_train, dtype=torch.float32)
    x_test = torch.tensor(x_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    batch_size = get_batch_size(x_train.shape[0], config['train'].get('batch_size'))
    print(f"Dataset: {config['data']['name']} | setting: {config['train']['setting']} | batch size: {batch_size}")

    model = DDAE(
        input_dim=x_train.shape[1],
        hidden_dim=config['model']['hidden_dim'],
        activation=config['model']['activation'],
        num_timesteps=config['diffusion']['num_timesteps'],
        beta_start=config['diffusion']['beta_start'],
        beta_end=config['diffusion']['beta_end'],
        scheduler=config['diffusion']['scheduler'],
        time_emb_dim=config['diffusion']['time_emb_dim'],
        time_emb_type=config['diffusion']['time_emb_type'],
        epochs=config['train']['epochs'],
        batch_size=batch_size,
        learning_rate=config['train']['lr'],
        eval_epochs=config['train']['eval_epochs'],
        device=get_device(),
        seed=seed,
    )
    model.fit(x_train, x_test, y_train, y_test)

    # Predict anomaly scores (fixed noise seed for reproducibility)
    scores = model.predict(x_test, noise_seed=seed)

    results = evaluate_anomaly_detection(scores=scores, labels=y_test.numpy())
    print("Evaluation Results:")
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    return results


if __name__ == '__main__':
    main()
