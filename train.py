from __future__ import absolute_import, division, print_function

from options import SRGOptions
from trainer import Trainer
from utils import set_random_seed


def main():
    opts = SRGOptions().parse()
    if opts.seed is not None:
        set_random_seed(opts.seed)
    trainer = Trainer(opts)
    trainer.train()


if __name__ == "__main__":
    main()
