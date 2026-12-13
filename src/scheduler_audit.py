"""Inspect terminal signal in the published scheduler without loading TherA weights."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.records import digest, dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scheduler',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    config = json.loads(args.scheduler.read_text())
    if config['beta_schedule'] != 'scaled_linear':
        raise ValueError('This audit expects a scaled-linear beta schedule')
    steps = config['num_train_timesteps']
    beta = np.linspace(np.sqrt(config['beta_start']),np.sqrt(config['beta_end']),steps)**2
    alpha_bar = np.cumprod(1-beta)
    amplitude = np.sqrt(alpha_bar)
    corrected = (amplitude-amplitude[-1])*amplitude[0]/(amplitude[0]-amplitude[-1])
    result = dict(scheduler_class=config['_class_name'],source_sha256=digest(args.scheduler),
                  terminal_signal_amplitude=amplitude[-1],terminal_signal_variance=alpha_bar[-1],
                  terminal_snr=alpha_bar[-1]/(1-alpha_bar[-1]),zero_snr_amplitude=corrected[-1],
                  num_train_timesteps=steps,
                  caveat='Public base scheduler configuration. Actual TherA inference may override it.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    dump(args.output,result)
    print(result)


if __name__=='__main__':
    main()
